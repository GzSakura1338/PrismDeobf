package io.prismdeobf.bridge;

import org.objectweb.asm.ClassReader;
import org.objectweb.asm.ClassWriter;
import org.objectweb.asm.Opcodes;
import org.objectweb.asm.Type;
import org.objectweb.asm.tree.AbstractInsnNode;
import org.objectweb.asm.tree.ClassNode;
import org.objectweb.asm.tree.FieldInsnNode;
import org.objectweb.asm.tree.FieldNode;
import org.objectweb.asm.tree.InsnNode;
import org.objectweb.asm.tree.IntInsnNode;
import org.objectweb.asm.tree.LdcInsnNode;
import org.objectweb.asm.tree.MethodInsnNode;
import org.objectweb.asm.tree.MethodNode;
import org.objectweb.asm.tree.analysis.Analyzer;
import org.objectweb.asm.tree.analysis.BasicValue;
import org.objectweb.asm.tree.analysis.BasicVerifier;

import java.io.FileOutputStream;
import java.io.InputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Enumeration;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.jar.JarEntry;
import java.util.jar.JarFile;
import java.util.jar.JarOutputStream;

public final class NativeObfJarPatcher {
    private NativeObfJarPatcher() {}

    private static final class Hierarchy {
        private final Map<String, ClassNode> classes;

        Hierarchy(Map<String, ClassNode> classes) {
            this.classes = classes;
        }

        boolean isInterface(String internalName) {
            if (internalName == null || internalName.startsWith("[")) {
                return false;
            }
            ClassNode cn = classes.get(internalName);
            if (cn != null) {
                return (cn.access & Opcodes.ACC_INTERFACE) != 0;
            }
            try {
                Class<?> c = Class.forName(internalName.replace('/', '.'), false, null);
                return c.isInterface();
            } catch (Throwable ignored) {
                return false;
            }
        }

        private String superOf(String internalName) {
            if ("java/lang/Object".equals(internalName)) {
                return null;
            }
            if (internalName.startsWith("[")) {
                return "java/lang/Object";
            }
            ClassNode cn = classes.get(internalName);
            if (cn != null) {
                return cn.superName;
            }
            try {
                Class<?> c = Class.forName(internalName.replace('/', '.'), false, null);
                Class<?> sup = c.getSuperclass();
                return sup == null ? null : sup.getName().replace('.', '/');
            } catch (Throwable ignored) {
                return "java/lang/Object";
            }
        }

        private List<String> interfacesOf(String internalName) {
            if (internalName.startsWith("[")) {
                return List.of("java/lang/Cloneable", "java/io/Serializable");
            }
            ClassNode cn = classes.get(internalName);
            if (cn != null) {
                return cn.interfaces == null ? List.of() : cn.interfaces;
            }
            try {
                Class<?> c = Class.forName(internalName.replace('/', '.'), false, null);
                List<String> out = new ArrayList<>();
                for (Class<?> itf : c.getInterfaces()) {
                    out.add(itf.getName().replace('.', '/'));
                }
                return out;
            } catch (Throwable ignored) {
                return List.of();
            }
        }

        boolean isAssignableFrom(String target, String sub) {
            if (target.equals(sub) || "java/lang/Object".equals(target)) {
                return true;
            }
            if (sub.startsWith("[") && target.startsWith("[")) {
                return sub.equals(target);
            }
            Set<String> seen = new HashSet<>();
            ArrayList<String> stack = new ArrayList<>();
            stack.add(sub);
            while (!stack.isEmpty()) {
                String cur = stack.remove(stack.size() - 1);
                if (!seen.add(cur)) {
                    continue;
                }
                if (target.equals(cur)) {
                    return true;
                }
                String sup = superOf(cur);
                if (sup != null) {
                    stack.add(sup);
                }
                stack.addAll(interfacesOf(cur));
            }
            return false;
        }

        String commonSuper(String type1, String type2) {
            if (type1.equals(type2)) {
                return type1;
            }
            if ("java/lang/Object".equals(type1) || "java/lang/Object".equals(type2)) {
                return "java/lang/Object";
            }
            if (isAssignableFrom(type1, type2)) {
                return type1;
            }
            if (isAssignableFrom(type2, type1)) {
                return type2;
            }
            if (isInterface(type1) || isInterface(type2)) {
                return "java/lang/Object";
            }
            String cur = type1;
            while (cur != null) {
                cur = superOf(cur);
                if (cur == null) {
                    return "java/lang/Object";
                }
                if (isAssignableFrom(cur, type2)) {
                    return cur;
                }
            }
            return "java/lang/Object";
        }
    }

    private static final class JarAwareClassWriter extends ClassWriter {
        private final Hierarchy h;

        JarAwareClassWriter(int flags, Hierarchy h) {
            super(flags);
            this.h = h;
        }

        @Override
        protected String getCommonSuperClass(String type1, String type2) {
            return h.commonSuper(type1, type2);
        }
    }

    private static boolean isRealInsn(AbstractInsnNode n) {
        int t = n.getType();
        return t != AbstractInsnNode.LABEL && t != AbstractInsnNode.LINE && t != AbstractInsnNode.FRAME;
    }

    private static boolean isIntPush(AbstractInsnNode n) {
        if (n instanceof InsnNode i) {
            int op = i.getOpcode();
            return op >= Opcodes.ICONST_M1 && op <= Opcodes.ICONST_5;
        }
        if (n instanceof IntInsnNode i) {
            return i.getOpcode() == Opcodes.BIPUSH || i.getOpcode() == Opcodes.SIPUSH;
        }
        if (n instanceof LdcInsnNode l) {
            return l.cst instanceof Integer;
        }
        return false;
    }

    private static boolean isClassLdc(AbstractInsnNode n) {
        return n instanceof LdcInsnNode l && l.cst instanceof Type;
    }

    private static int stripLoaderHooks(ClassNode cn, String loaderClass, List<String> warnings) {
        int stripped = 0;
        for (MethodNode mn : cn.methods) {
            if (!"<clinit>".equals(mn.name) || !"()V".equals(mn.desc) || mn.instructions == null) {
                continue;
            }
            List<AbstractInsnNode> toRemove = new ArrayList<>();
            for (AbstractInsnNode cur = mn.instructions.getFirst(); cur != null; cur = cur.getNext()) {
                if (cur instanceof MethodInsnNode mi
                        && mi.getOpcode() == Opcodes.INVOKESTATIC
                        && loaderClass.equals(mi.owner)
                        && "___".equals(mi.name)
                        && "(ILjava/lang/Class;)V".equals(mi.desc)) {
                    AbstractInsnNode p1 = cur.getPrevious();
                    while (p1 != null && !isRealInsn(p1)) p1 = p1.getPrevious();
                    AbstractInsnNode p2 = p1 != null ? p1.getPrevious() : null;
                    while (p2 != null && !isRealInsn(p2)) p2 = p2.getPrevious();
                    if (p1 != null && p2 != null && isClassLdc(p1) && isIntPush(p2)) {
                        toRemove.add(p2);
                        toRemove.add(p1);
                        toRemove.add(cur);
                        stripped++;
                    } else {
                        warnings.add("非预期 <clinit> 注册钩子: " + cn.name
                                + " p2=" + (p2 == null ? "null" : p2.getClass().getSimpleName() + ":" + p2.getOpcode())
                                + " p1=" + (p1 == null ? "null" : p1.getClass().getSimpleName() + ":" + p1.getOpcode()));
                    }
                }
            }
            for (AbstractInsnNode rem : toRemove) {
                mn.instructions.remove(rem);
            }
        }
        return stripped;
    }

    private static int calibrateMethodInvokesAndCollectPools(
            MethodNode mn,
            Hierarchy h,
            String hiddenClass,
            Set<String> poolFields
    ) {
        int unknownRefs = 0;
        for (AbstractInsnNode cur = mn.instructions.getFirst(); cur != null; cur = cur.getNext()) {
            if (cur instanceof MethodInsnNode mi) {
                if ("unknown".equals(mi.owner) || "unknown".equals(mi.desc)) {
                    unknownRefs++;
                }
                boolean isItf = h.isInterface(mi.owner);
                int op = mi.getOpcode();
                if (op == Opcodes.INVOKEVIRTUAL && isItf) {
                    mi.setOpcode(Opcodes.INVOKEINTERFACE);
                    mi.itf = true;
                } else if (op == Opcodes.INVOKEINTERFACE) {
                    mi.itf = true;
                } else if (op == Opcodes.INVOKESTATIC || op == Opcodes.INVOKESPECIAL) {
                    mi.itf = isItf;
                }
            } else if (cur instanceof FieldInsnNode fi) {
                if ("unknown".equals(fi.owner) || "unknown".equals(fi.desc)) {
                    unknownRefs++;
                }
                if (hiddenClass != null
                        && hiddenClass.equals(fi.owner)
                        && fi.name != null
                        && fi.name.startsWith("pool_")
                        && (fi.getOpcode() == Opcodes.GETSTATIC || fi.getOpcode() == Opcodes.PUTSTATIC)) {
                    poolFields.add(fi.name);
                }
            }
        }
        return unknownRefs;
    }

    public static void main(String[] args) throws Exception {
        Path srcJar = null;
        Path bundlePath = null;
        Path outJar = null;
        String loaderClass = "skidonion/vJVcE/___";
        String hiddenClass = "skidonion/vJVcE/___/____";
        Set<String> removeEntries = new HashSet<>();
        boolean allowRemainingNative = false;

        for (int i = 0; i < args.length; i++) {
            switch (args[i]) {
                case "--src-jar" -> srcJar = Path.of(args[++i]);
                case "--bundle" -> bundlePath = Path.of(args[++i]);
                case "--out-jar" -> outJar = Path.of(args[++i]);
                case "--loader-class" -> loaderClass = args[++i];
                case "--hidden-class" -> hiddenClass = args[++i];
                case "--remove-entries" -> {
                    for (String part : args[++i].split(",")) {
                        String trimmed = part.trim();
                        if (!trimmed.isEmpty()) {
                            removeEntries.add(trimmed);
                        }
                    }
                }
                case "--allow-remaining-native" -> allowRemainingNative = true;
                default -> throw new IllegalArgumentException("未知参数: " + args[i]);
            }
        }
        if (srcJar == null || bundlePath == null || outJar == null) {
            throw new IllegalArgumentException(
                    "用法: NativeObfJarPatcher --src-jar <src.jar> --bundle <lift_bundle.jsonl> --out-jar <out.jar> "
                            + "[--loader-class <cls>] [--hidden-class <cls>] [--remove-entries <csv>] [--allow-remaining-native]");
        }

        if (outJar.getParent() != null) {
            Files.createDirectories(outJar.getParent());
        }

        Map<String, ClassNode> classMap = new LinkedHashMap<>();
        Map<String, byte[]> origClassBytes = new LinkedHashMap<>();
        Map<String, byte[]> resources = new LinkedHashMap<>();
        int removedEntries = 0;

        try (JarFile jf = new JarFile(srcJar.toFile())) {
            Enumeration<JarEntry> en = jf.entries();
            while (en.hasMoreElements()) {
                JarEntry je = en.nextElement();
                String name = je.getName();
                if (removeEntries.contains(name)) {
                    removedEntries++;
                    continue;
                }
                if (je.isDirectory()) {
                    continue;
                }
                try (InputStream is = jf.getInputStream(je)) {
                    byte[] bytes = is.readAllBytes();
                    if (name.endsWith(".class")) {
                        ClassNode cn = new ClassNode();
                        new ClassReader(bytes).accept(cn, 0);
                        classMap.put(cn.name, cn);
                        origClassBytes.put(cn.name, bytes);
                    } else {
                        resources.put(name, bytes);
                    }
                }
            }
        }

        Hierarchy hierarchy = new Hierarchy(classMap);
        Set<String> touchedClasses = new LinkedHashSet<>();
        List<String> clinitWarnings = new ArrayList<>();
        int cleanedClinits = 0;

        for (ClassNode cn : classMap.values()) {
            int n = stripLoaderHooks(cn, loaderClass, clinitWarnings);
            if (n > 0) {
                cleanedClinits += n;
                touchedClasses.add(cn.name);
            }
        }

        List<LiftBundleReader.LiftRecord> records = LiftBundleReader.readJsonl(bundlePath);
        int patchedMethods = 0;
        int unknownRefs = 0;
        Set<String> poolFields = new LinkedHashSet<>();

        for (LiftBundleReader.LiftRecord rec : records) {
            String owner = rec.owner();
            ClassNode cn = classMap.get(owner);
            if (cn == null) {
                cn = new ClassNode();
                cn.visit(Opcodes.V17, Opcodes.ACC_PUBLIC | Opcodes.ACC_SUPER, owner, null, "java/lang/Object", null);
                classMap.put(owner, cn);
            }
            MethodNode lifted = PrismLiftEmitter.buildMethod(rec, hierarchy::isInterface);
            unknownRefs += calibrateMethodInvokesAndCollectPools(lifted, hierarchy, hiddenClass, poolFields);

            MethodNode existing = null;
            for (MethodNode mn : cn.methods) {
                if (mn.name.equals(rec.name()) && mn.desc.equals(rec.desc())) {
                    existing = mn;
                    break;
                }
            }
            if (existing != null) {
                existing.access = existing.access & ~Opcodes.ACC_NATIVE;
                existing.instructions = lifted.instructions;
                existing.tryCatchBlocks = lifted.tryCatchBlocks;
                existing.localVariables = null;
                existing.parameters = null;
            } else {
                lifted.access = lifted.access & ~Opcodes.ACC_NATIVE;
                cn.methods.add(lifted);
            }
            patchedMethods++;
            touchedClasses.add(owner);
        }

        int addedPoolFields = 0;
        if (!poolFields.isEmpty() && hiddenClass != null && !hiddenClass.isEmpty()) {
            ClassNode hcn = classMap.get(hiddenClass);
            if (hcn == null) {
                hcn = new ClassNode();
                hcn.visit(Opcodes.V17, Opcodes.ACC_PUBLIC | Opcodes.ACC_SUPER, hiddenClass, null, "java/lang/Object", null);
                classMap.put(hiddenClass, hcn);
            }
            Set<String> existingFields = new HashSet<>();
            for (FieldNode fn : hcn.fields) {
                existingFields.add(fn.name);
            }
            for (String pf : poolFields) {
                if (existingFields.add(pf)) {
                    hcn.fields.add(new FieldNode(
                            Opcodes.ACC_PUBLIC | Opcodes.ACC_STATIC,
                            pf,
                            "Ljava/lang/Object;",
                            null,
                            null
                    ));
                    addedPoolFields++;
                }
            }
            touchedClasses.add(hiddenClass);
        }

        int remainingNative = 0;
        int loaderRefs = 0;
        int verifyPass = 0;
        int verifyFail = 0;
        int frameFail = 0;
        int writtenEntries = 0;
        List<String> verifyErrs = new ArrayList<>();

        try (JarOutputStream jos = new JarOutputStream(new FileOutputStream(outJar.toFile()))) {
            for (Map.Entry<String, byte[]> re : resources.entrySet()) {
                jos.putNextEntry(new JarEntry(re.getKey()));
                jos.write(re.getValue());
                jos.closeEntry();
                writtenEntries++;
            }
            for (ClassNode cn : classMap.values()) {
                for (MethodNode mn : cn.methods) {
                    if ((mn.access & Opcodes.ACC_NATIVE) != 0) {
                        remainingNative++;
                        System.out.println("REMAINING_NATIVE " + cn.name + "." + mn.name + mn.desc);
                    }
                    if (mn.instructions != null && loaderClass != null && !loaderClass.isEmpty()) {
                        for (AbstractInsnNode n = mn.instructions.getFirst(); n != null; n = n.getNext()) {
                            if (n instanceof MethodInsnNode mi && loaderClass.equals(mi.owner)) {
                                loaderRefs++;
                                System.out.println("LOADER_REF " + cn.name + "." + mn.name + mn.desc + " -> " + mi.owner + "." + mi.name);
                            }
                        }
                    }
                }
                byte[] outBytes;
                if (touchedClasses.contains(cn.name)) {
                    try {
                        JarAwareClassWriter cw = new JarAwareClassWriter(ClassWriter.COMPUTE_FRAMES | ClassWriter.COMPUTE_MAXS, hierarchy);
                        cn.accept(cw);
                        outBytes = cw.toByteArray();
                    } catch (Throwable ex) {
                        frameFail++;
                        System.out.println("FRAME_FAIL " + cn.name + ": " + ex.getClass().getSimpleName() + ": " + ex.getMessage());
                        continue;
                    }
                    ClassNode checkCn = new ClassNode();
                    new ClassReader(outBytes).accept(checkCn, 0);
                    for (MethodNode cmn : checkCn.methods) {
                        try {
                            new Analyzer<BasicValue>(new BasicVerifier()).analyze(checkCn.name, cmn);
                            verifyPass++;
                        } catch (Throwable ex) {
                            verifyFail++;
                            verifyErrs.add(checkCn.name + "." + cmn.name + cmn.desc + ": " + ex.getClass().getSimpleName() + ": " + ex.getMessage());
                        }
                    }
                } else {
                    outBytes = origClassBytes.get(cn.name);
                }
                jos.putNextEntry(new JarEntry(cn.name + ".class"));
                jos.write(outBytes);
                jos.closeEntry();
                writtenEntries++;
            }
        }

        for (String w : clinitWarnings) {
            System.out.println("CLINIT_WARN " + w);
        }
        for (String ve : verifyErrs) {
            System.out.println("VERIFY_FAIL " + ve);
        }
        System.out.printf(
                "完成合回 -> %s%n"
                        + "写入条目=%d (类=%d, 资源=%d), 移除条目=%d, 清理<clinit>=%d%n"
                        + "还原方法=%d, 补齐池字段=%d, BasicVerifier通过=%d, BasicVerifier失败=%d, Frame失败=%d, 剩余native=%d, unknown引用=%d, loader引用=%d%n",
                outJar, writtenEntries, classMap.size(), resources.size(), removedEntries, cleanedClinits,
                patchedMethods, addedPoolFields, verifyPass, verifyFail, frameFail, remainingNative, unknownRefs, loaderRefs
        );
        if (verifyFail > 0 || frameFail > 0 || unknownRefs > 0 || loaderRefs > 0
                || !clinitWarnings.isEmpty() || (!allowRemainingNative && remainingNative > 0)) {
            System.exit(2);
        }
    }
}
