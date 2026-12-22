package io.prismdeobf.bridge;

import org.objectweb.asm.ClassReader;
import org.objectweb.asm.ClassWriter;
import org.objectweb.asm.Opcodes;
import org.objectweb.asm.tree.ClassNode;
import org.objectweb.asm.tree.MethodNode;
import org.objectweb.asm.tree.analysis.Analyzer;
import org.objectweb.asm.tree.analysis.BasicValue;
import org.objectweb.asm.tree.analysis.BasicVerifier;

import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

final class ClassHierarchy {
    private final Map<String, ClassNode> classes;

    ClassHierarchy(Map<String, ClassNode> classes) {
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

    static int verifyClassMethods(byte[] classBytes, List<String> errors) {
        ClassNode checkCn = new ClassNode();
        new ClassReader(classBytes).accept(checkCn, 0);
        int pass = 0;
        for (MethodNode cmn : checkCn.methods) {
            try {
                new Analyzer<BasicValue>(new BasicVerifier()).analyze(checkCn.name, cmn);
                pass++;
            } catch (Throwable ex) {
                errors.add(checkCn.name + "." + cmn.name + cmn.desc + ": " + ex.getClass().getSimpleName() + ": " + ex.getMessage());
            }
        }
        return pass;
    }

    static final class JarAwareClassWriter extends ClassWriter {
        private final ClassHierarchy h;

        JarAwareClassWriter(int flags, ClassHierarchy h) {
            super(flags);
            this.h = h;
        }

        @Override
        protected String getCommonSuperClass(String type1, String type2) {
            return h.commonSuper(type1, type2);
        }
    }
}
