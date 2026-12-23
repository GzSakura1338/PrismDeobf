package io.prismdeobf.bridge;

import org.objectweb.asm.ClassReader;
import org.objectweb.asm.ClassWriter;
import org.objectweb.asm.Handle;
import org.objectweb.asm.Opcodes;
import org.objectweb.asm.Type;
import org.objectweb.asm.tree.AbstractInsnNode;
import org.objectweb.asm.tree.ClassNode;
import org.objectweb.asm.tree.FieldInsnNode;
import org.objectweb.asm.tree.InsnList;
import org.objectweb.asm.tree.InsnNode;
import org.objectweb.asm.tree.IntInsnNode;
import org.objectweb.asm.tree.InvokeDynamicInsnNode;
import org.objectweb.asm.tree.JumpInsnNode;
import org.objectweb.asm.tree.LabelNode;
import org.objectweb.asm.tree.LdcInsnNode;
import org.objectweb.asm.tree.LookupSwitchInsnNode;
import org.objectweb.asm.tree.MethodInsnNode;
import org.objectweb.asm.tree.MethodNode;
import org.objectweb.asm.tree.MultiANewArrayInsnNode;
import org.objectweb.asm.tree.TableSwitchInsnNode;
import org.objectweb.asm.tree.TryCatchBlockNode;
import org.objectweb.asm.tree.TypeInsnNode;
import org.objectweb.asm.tree.VarInsnNode;

import java.io.BufferedReader;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Enumeration;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.jar.JarEntry;
import java.util.jar.JarFile;
import java.util.jar.JarOutputStream;

public final class SekaiJarPatcher {
    private static final Map<String, Integer> INSN_OPS = new HashMap<>();
    private static final Map<String, Integer> INT_OPS = new HashMap<>();
    private static final Map<String, Integer> VAR_OPS = new HashMap<>();
    private static final Map<String, Integer> TYPE_OPS = new HashMap<>();
    private static final Map<String, Integer> FIELD_OPS = new HashMap<>();
    private static final Map<String, Integer> METHOD_OPS = new HashMap<>();
    private static final Map<String, Integer> JUMP_OPS = new HashMap<>();

    static {
        INSN_OPS.put("ACONST_NULL", Opcodes.ACONST_NULL);
        INSN_OPS.put("ICONST_M1", Opcodes.ICONST_M1);
        INSN_OPS.put("ICONST_0", Opcodes.ICONST_0);
        INSN_OPS.put("ICONST_1", Opcodes.ICONST_1);
        INSN_OPS.put("ICONST_2", Opcodes.ICONST_2);
        INSN_OPS.put("ICONST_3", Opcodes.ICONST_3);
        INSN_OPS.put("ICONST_4", Opcodes.ICONST_4);
        INSN_OPS.put("ICONST_5", Opcodes.ICONST_5);
        INSN_OPS.put("LCONST_0", Opcodes.LCONST_0);
        INSN_OPS.put("LCONST_1", Opcodes.LCONST_1);
        INSN_OPS.put("FCONST_0", Opcodes.FCONST_0);
        INSN_OPS.put("FCONST_1", Opcodes.FCONST_1);
        INSN_OPS.put("FCONST_2", Opcodes.FCONST_2);
        INSN_OPS.put("DCONST_0", Opcodes.DCONST_0);
        INSN_OPS.put("DCONST_1", Opcodes.DCONST_1);
        INSN_OPS.put("POP", Opcodes.POP);
        INSN_OPS.put("POP2", Opcodes.POP2);
        INSN_OPS.put("DUP", Opcodes.DUP);
        INSN_OPS.put("DUP2", Opcodes.DUP2);
        INSN_OPS.put("SWAP", Opcodes.SWAP);
        INSN_OPS.put("IADD", Opcodes.IADD);
        INSN_OPS.put("LADD", Opcodes.LADD);
        INSN_OPS.put("FADD", Opcodes.FADD);
        INSN_OPS.put("DADD", Opcodes.DADD);
        INSN_OPS.put("ISUB", Opcodes.ISUB);
        INSN_OPS.put("LSUB", Opcodes.LSUB);
        INSN_OPS.put("FSUB", Opcodes.FSUB);
        INSN_OPS.put("DSUB", Opcodes.DSUB);
        INSN_OPS.put("IMUL", Opcodes.IMUL);
        INSN_OPS.put("LMUL", Opcodes.LMUL);
        INSN_OPS.put("FMUL", Opcodes.FMUL);
        INSN_OPS.put("DMUL", Opcodes.DMUL);
        INSN_OPS.put("IDIV", Opcodes.IDIV);
        INSN_OPS.put("LDIV", Opcodes.LDIV);
        INSN_OPS.put("FDIV", Opcodes.FDIV);
        INSN_OPS.put("DDIV", Opcodes.DDIV);
        INSN_OPS.put("IREM", Opcodes.IREM);
        INSN_OPS.put("LREM", Opcodes.LREM);
        INSN_OPS.put("FREM", Opcodes.FREM);
        INSN_OPS.put("DREM", Opcodes.DREM);
        INSN_OPS.put("INEG", Opcodes.INEG);
        INSN_OPS.put("LNEG", Opcodes.LNEG);
        INSN_OPS.put("FNEG", Opcodes.FNEG);
        INSN_OPS.put("DNEG", Opcodes.DNEG);
        INSN_OPS.put("ISHL", Opcodes.ISHL);
        INSN_OPS.put("LSHL", Opcodes.LSHL);
        INSN_OPS.put("ISHR", Opcodes.ISHR);
        INSN_OPS.put("LSHR", Opcodes.LSHR);
        INSN_OPS.put("IUSHR", Opcodes.IUSHR);
        INSN_OPS.put("LUSHR", Opcodes.LUSHR);
        INSN_OPS.put("IAND", Opcodes.IAND);
        INSN_OPS.put("LAND", Opcodes.LAND);
        INSN_OPS.put("IOR", Opcodes.IOR);
        INSN_OPS.put("LOR", Opcodes.LOR);
        INSN_OPS.put("IXOR", Opcodes.IXOR);
        INSN_OPS.put("LXOR", Opcodes.LXOR);
        INSN_OPS.put("I2L", Opcodes.I2L);
        INSN_OPS.put("I2F", Opcodes.I2F);
        INSN_OPS.put("I2D", Opcodes.I2D);
        INSN_OPS.put("L2I", Opcodes.L2I);
        INSN_OPS.put("L2F", Opcodes.L2F);
        INSN_OPS.put("L2D", Opcodes.L2D);
        INSN_OPS.put("F2I", Opcodes.F2I);
        INSN_OPS.put("F2L", Opcodes.F2L);
        INSN_OPS.put("F2D", Opcodes.F2D);
        INSN_OPS.put("D2I", Opcodes.D2I);
        INSN_OPS.put("D2L", Opcodes.D2L);
        INSN_OPS.put("D2F", Opcodes.D2F);
        INSN_OPS.put("I2B", Opcodes.I2B);
        INSN_OPS.put("I2C", Opcodes.I2C);
        INSN_OPS.put("I2S", Opcodes.I2S);
        INSN_OPS.put("LCMP", Opcodes.LCMP);
        INSN_OPS.put("FCMPL", Opcodes.FCMPL);
        INSN_OPS.put("FCMPG", Opcodes.FCMPG);
        INSN_OPS.put("DCMPL", Opcodes.DCMPL);
        INSN_OPS.put("DCMPG", Opcodes.DCMPG);
        INSN_OPS.put("IALOAD", Opcodes.IALOAD);
        INSN_OPS.put("LALOAD", Opcodes.LALOAD);
        INSN_OPS.put("FALOAD", Opcodes.FALOAD);
        INSN_OPS.put("DALOAD", Opcodes.DALOAD);
        INSN_OPS.put("AALOAD", Opcodes.AALOAD);
        INSN_OPS.put("BALOAD", Opcodes.BALOAD);
        INSN_OPS.put("CALOAD", Opcodes.CALOAD);
        INSN_OPS.put("SALOAD", Opcodes.SALOAD);
        INSN_OPS.put("IASTORE", Opcodes.IASTORE);
        INSN_OPS.put("LASTORE", Opcodes.LASTORE);
        INSN_OPS.put("FASTORE", Opcodes.FASTORE);
        INSN_OPS.put("DASTORE", Opcodes.DASTORE);
        INSN_OPS.put("AASTORE", Opcodes.AASTORE);
        INSN_OPS.put("BASTORE", Opcodes.BASTORE);
        INSN_OPS.put("CASTORE", Opcodes.CASTORE);
        INSN_OPS.put("SASTORE", Opcodes.SASTORE);
        INSN_OPS.put("NOP", Opcodes.NOP);
        INSN_OPS.put("ARRAYLENGTH", Opcodes.ARRAYLENGTH);
        INSN_OPS.put("MONITORENTER", Opcodes.MONITORENTER);
        INSN_OPS.put("MONITOREXIT", Opcodes.MONITOREXIT);
        INSN_OPS.put("ATHROW", Opcodes.ATHROW);
        INSN_OPS.put("IRETURN", Opcodes.IRETURN);
        INSN_OPS.put("LRETURN", Opcodes.LRETURN);
        INSN_OPS.put("FRETURN", Opcodes.FRETURN);
        INSN_OPS.put("DRETURN", Opcodes.DRETURN);
        INSN_OPS.put("ARETURN", Opcodes.ARETURN);
        INSN_OPS.put("RETURN", Opcodes.RETURN);

        INT_OPS.put("BIPUSH", Opcodes.BIPUSH);
        INT_OPS.put("SIPUSH", Opcodes.SIPUSH);
        INT_OPS.put("NEWARRAY", Opcodes.NEWARRAY);

        VAR_OPS.put("ILOAD", Opcodes.ILOAD);
        VAR_OPS.put("LLOAD", Opcodes.LLOAD);
        VAR_OPS.put("FLOAD", Opcodes.FLOAD);
        VAR_OPS.put("DLOAD", Opcodes.DLOAD);
        VAR_OPS.put("ALOAD", Opcodes.ALOAD);
        VAR_OPS.put("ISTORE", Opcodes.ISTORE);
        VAR_OPS.put("LSTORE", Opcodes.LSTORE);
        VAR_OPS.put("FSTORE", Opcodes.FSTORE);
        VAR_OPS.put("DSTORE", Opcodes.DSTORE);
        VAR_OPS.put("ASTORE", Opcodes.ASTORE);

        TYPE_OPS.put("NEW", Opcodes.NEW);
        TYPE_OPS.put("ANEWARRAY", Opcodes.ANEWARRAY);
        TYPE_OPS.put("CHECKCAST", Opcodes.CHECKCAST);
        TYPE_OPS.put("INSTANCEOF", Opcodes.INSTANCEOF);

        FIELD_OPS.put("GETSTATIC", Opcodes.GETSTATIC);
        FIELD_OPS.put("PUTSTATIC", Opcodes.PUTSTATIC);
        FIELD_OPS.put("GETFIELD", Opcodes.GETFIELD);
        FIELD_OPS.put("PUTFIELD", Opcodes.PUTFIELD);

        METHOD_OPS.put("INVOKESTATIC", Opcodes.INVOKESTATIC);
        METHOD_OPS.put("INVOKEVIRTUAL", Opcodes.INVOKEVIRTUAL);
        METHOD_OPS.put("INVOKESPECIAL", Opcodes.INVOKESPECIAL);
        METHOD_OPS.put("INVOKEINTERFACE", Opcodes.INVOKEINTERFACE);

        JUMP_OPS.put("GOTO", Opcodes.GOTO);
        JUMP_OPS.put("IFEQ", Opcodes.IFEQ);
        JUMP_OPS.put("IFNE", Opcodes.IFNE);
        JUMP_OPS.put("IFLT", Opcodes.IFLT);
        JUMP_OPS.put("IFGE", Opcodes.IFGE);
        JUMP_OPS.put("IFGT", Opcodes.IFGT);
        JUMP_OPS.put("IFLE", Opcodes.IFLE);
        JUMP_OPS.put("IF_ICMPEQ", Opcodes.IF_ICMPEQ);
        JUMP_OPS.put("IF_ICMPNE", Opcodes.IF_ICMPNE);
        JUMP_OPS.put("IF_ICMPLT", Opcodes.IF_ICMPLT);
        JUMP_OPS.put("IF_ICMPGE", Opcodes.IF_ICMPGE);
        JUMP_OPS.put("IF_ICMPGT", Opcodes.IF_ICMPGT);
        JUMP_OPS.put("IF_ICMPLE", Opcodes.IF_ICMPLE);
        JUMP_OPS.put("IF_ACMPEQ", Opcodes.IF_ACMPEQ);
        JUMP_OPS.put("IF_ACMPNE", Opcodes.IF_ACMPNE);
        JUMP_OPS.put("IFNULL", Opcodes.IFNULL);
        JUMP_OPS.put("IFNONNULL", Opcodes.IFNONNULL);
    }

    private static Object decodeTypedConst(Map<String, Object> m, ClassHierarchy h) {
        String t = (String) m.get("t");
        return switch (t) {
            case "I" -> Integer.valueOf(((Number) m.get("v")).intValue());
            case "J" -> Long.valueOf(((Number) m.get("v")).longValue());
            case "F" -> Float.valueOf(Float.intBitsToFloat(((Number) m.get("v")).intValue()));
            case "D" -> Double.valueOf(Double.longBitsToDouble(((Number) m.get("v")).longValue()));
            case "S" -> (String) m.get("v");
            case "T" -> {
                String d = (String) m.get("v");
                yield (d.startsWith("[") || (d.startsWith("L") && d.endsWith(";"))) ? Type.getType(d) : Type.getObjectType(d);
            }
            case "MT" -> Type.getMethodType((String) m.get("v"));
            case "MH" -> {
                int tag = ((Number) m.get("tag")).intValue();
                String owner = (String) m.get("owner");
                String name = (String) m.get("name");
                String desc = (String) m.get("desc");
                yield new Handle(tag, owner, name, desc, h.isInterface(owner));
            }
            default -> throw new IllegalArgumentException("Unknown typed const: " + m);
        };
    }

    @SuppressWarnings("unchecked")
    private static void applyMethodBundle(MethodNode mn, Map<String, Object> spec, ClassHierarchy h) {
        mn.access &= ~Opcodes.ACC_NATIVE;
        mn.instructions = new InsnList();
        mn.tryCatchBlocks = new ArrayList<>();
        mn.localVariables = null;

        List<Map<String, Object>> insns = (List<Map<String, Object>>) spec.get("insns");
        Map<String, LabelNode> labels = new HashMap<>();
        for (Map<String, Object> ins : insns) {
            if ("LABEL".equals(ins.get("op"))) {
                labels.put((String) ins.get("name"), new LabelNode());
            }
        }
        Set<LabelNode> placedLabels = new HashSet<>();
        for (Map<String, Object> ins : insns) {
            String op = (String) ins.get("op");
            switch (op) {
                case "LABEL" -> {
                    LabelNode ln = labels.get((String) ins.get("name"));
                    mn.instructions.add(ln);
                    placedLabels.add(ln);
                }
                case "INSN" -> mn.instructions.add(new InsnNode(INSN_OPS.get((String) ins.get("opcode"))));
                case "INT" -> mn.instructions.add(new IntInsnNode(INT_OPS.get((String) ins.get("opcode")), ((Number) ins.get("operand")).intValue()));
                case "VAR" -> mn.instructions.add(new VarInsnNode(VAR_OPS.get((String) ins.get("opcode")), ((Number) ins.get("var")).intValue()));
                case "LDC" -> mn.instructions.add(new LdcInsnNode(decodeTypedConst(ins, h)));
                case "TYPE" -> mn.instructions.add(new TypeInsnNode(TYPE_OPS.get((String) ins.get("opcode")), (String) ins.get("desc")));
                case "FIELD" -> mn.instructions.add(new FieldInsnNode(
                        FIELD_OPS.get((String) ins.get("opcode")),
                        (String) ins.get("owner"),
                        (String) ins.get("name"),
                        (String) ins.get("desc")));
                case "METHOD" -> {
                    String opc = (String) ins.get("opcode");
                    String owner = (String) ins.get("owner");
                    String name = (String) ins.get("name");
                    String desc = (String) ins.get("desc");
                    boolean isItf = h.isInterface(owner);
                    int opcode = METHOD_OPS.get(opc);
                    if (opcode == Opcodes.INVOKEVIRTUAL && isItf) {
                        opcode = Opcodes.INVOKEINTERFACE;
                    }
                    mn.instructions.add(new MethodInsnNode(opcode, owner, name, desc, isItf));
                }
                case "INDY" -> {
                    String bsmOwner = (String) ins.get("bsmOwner");
                    Handle bsm = new Handle(
                            Opcodes.H_INVOKESTATIC,
                            bsmOwner,
                            (String) ins.get("bsmName"),
                            (String) ins.get("bsmDesc"),
                            h.isInterface(bsmOwner));
                    List<Map<String, Object>> rawArgs = (List<Map<String, Object>>) ins.get("bsmArgs");
                    Object[] bsmArgs = new Object[rawArgs.size()];
                    for (int k = 0; k < rawArgs.size(); k++) {
                        bsmArgs[k] = decodeTypedConst(rawArgs.get(k), h);
                    }
                    mn.instructions.add(new InvokeDynamicInsnNode((String) ins.get("name"), (String) ins.get("desc"), bsm, bsmArgs));
                }
                case "JUMP" -> {
                    LabelNode target = labels.get((String) ins.get("target"));
                    if (target == null) {
                        throw new IllegalStateException("Missing label: " + ins.get("target"));
                    }
                    mn.instructions.add(new JumpInsnNode(JUMP_OPS.get((String) ins.get("opcode")), target));
                }
                case "MULTIANEWARRAY" -> {
                    String desc = (String) ins.get("desc");
                    int dims = ((Number) ins.get("dims")).intValue();
                    mn.instructions.add(new MultiANewArrayInsnNode(desc, dims));
                }
                case "TABLESWITCH" -> {
                    int min = ((Number) ins.get("min")).intValue();
                    int max = ((Number) ins.get("max")).intValue();
                    LabelNode dflt = labels.get((String) ins.get("default"));
                    List<String> tgts = (List<String>) ins.get("labels");
                    LabelNode[] arr = new LabelNode[tgts.size()];
                    for (int k = 0; k < tgts.size(); k++) {
                        arr[k] = labels.get(tgts.get(k));
                    }
                    mn.instructions.add(new TableSwitchInsnNode(min, max, dflt, arr));
                }
                case "LOOKUPSWITCH" -> {
                    LabelNode dflt = labels.get((String) ins.get("default"));
                    List<Number> keyList = (List<Number>) ins.get("keys");
                    List<String> tgts = (List<String>) ins.get("labels");
                    int[] keys = new int[keyList.size()];
                    LabelNode[] arr = new LabelNode[tgts.size()];
                    for (int k = 0; k < keyList.size(); k++) {
                        keys[k] = keyList.get(k).intValue();
                        arr[k] = labels.get(tgts.get(k));
                    }
                    mn.instructions.add(new LookupSwitchInsnNode(dflt, keys, arr));
                }
                default -> throw new IllegalArgumentException("Unknown insn op: " + op);
            }
        }

        List<Map<String, Object>> tcs = (List<Map<String, Object>>) spec.get("try_catches");
        for (Map<String, Object> tc : tcs) {
            LabelNode ls = labels.get((String) tc.get("start"));
            LabelNode le = labels.get((String) tc.get("end"));
            LabelNode lh = labels.get((String) tc.get("handler"));
            String typ = (String) tc.get("type");
            if (ls != null && le != null && lh != null && placedLabels.contains(ls) && placedLabels.contains(le) && placedLabels.contains(lh)) {
                mn.tryCatchBlocks.add(new TryCatchBlockNode(ls, le, lh, typ));
            }
        }
    }

    private static boolean isSekaiLoaderCall(MethodInsnNode m, String stripPrefix, String loaderClass) {
        if (m.getOpcode() != Opcodes.INVOKESTATIC || !"()V".equals(m.desc)) {
            return false;
        }
        if (loaderClass != null && !loaderClass.isEmpty() && loaderClass.equals(m.owner)) {
            return true;
        }
        if (stripPrefix != null && !stripPrefix.isEmpty()) {
            return (stripPrefix + "loader/SekaiProtectionLoader").equals(m.owner) && "init".equals(m.name);
        }
        return false;
    }

    private static boolean isClassRegisterMethod(MethodNode mn) {
        return (mn.access & (Opcodes.ACC_STATIC | Opcodes.ACC_NATIVE)) == (Opcodes.ACC_STATIC | Opcodes.ACC_NATIVE)
                && "(Ljava/lang/invoke/MethodHandles$Lookup;)V".equals(mn.desc);
    }

    private static boolean stripClinitSekaiHook(ClassNode cn, String stripPrefix, String loaderClass, Set<String> removedRegisterNames) {
        if ((stripPrefix == null || stripPrefix.isEmpty()) && (loaderClass == null || loaderClass.isEmpty()) && removedRegisterNames.isEmpty()) {
            return false;
        }
        MethodNode clinit = null;
        for (MethodNode mn : cn.methods) {
            if ("<clinit>".equals(mn.name) && "()V".equals(mn.desc)) {
                clinit = mn;
                break;
            }
        }
        if (clinit == null || clinit.instructions == null) {
            return false;
        }
        List<AbstractInsnNode> real = new ArrayList<>();
        for (AbstractInsnNode n = clinit.instructions.getFirst(); n != null; n = n.getNext()) {
            if (n.getType() == AbstractInsnNode.LABEL || n.getType() == AbstractInsnNode.LINE || n.getType() == AbstractInsnNode.FRAME) {
                continue;
            }
            real.add(n);
        }
        boolean modified = false;
        Set<AbstractInsnNode> toRemove = new HashSet<>();
        for (int i = 0; i < real.size(); i++) {
            if (i + 2 < real.size()
                    && real.get(i) instanceof MethodInsnNode m0
                    && isSekaiLoaderCall(m0, stripPrefix, loaderClass)
                    && real.get(i + 1) instanceof MethodInsnNode m1
                    && m1.getOpcode() == Opcodes.INVOKESTATIC
                    && "java/lang/invoke/MethodHandles".equals(m1.owner)
                    && "lookup".equals(m1.name)
                    && real.get(i + 2) instanceof MethodInsnNode m2
                    && m2.getOpcode() == Opcodes.INVOKESTATIC
                    && cn.name.equals(m2.owner)
                    && "(Ljava/lang/invoke/MethodHandles$Lookup;)V".equals(m2.desc)
                    && ("$sekaiLoader".equals(m2.name) || removedRegisterNames.contains(m2.name))) {
                toRemove.add(real.get(i));
                toRemove.add(real.get(i + 1));
                toRemove.add(real.get(i + 2));
                i += 2;
                modified = true;
            } else if (i + 1 < real.size()
                    && real.get(i) instanceof MethodInsnNode m1
                    && m1.getOpcode() == Opcodes.INVOKESTATIC
                    && "java/lang/invoke/MethodHandles".equals(m1.owner)
                    && "lookup".equals(m1.name)
                    && real.get(i + 1) instanceof MethodInsnNode m2
                    && m2.getOpcode() == Opcodes.INVOKESTATIC
                    && cn.name.equals(m2.owner)
                    && "(Ljava/lang/invoke/MethodHandles$Lookup;)V".equals(m2.desc)
                    && ("$sekaiLoader".equals(m2.name) || removedRegisterNames.contains(m2.name))) {
                toRemove.add(real.get(i));
                toRemove.add(real.get(i + 1));
                i += 1;
                modified = true;
            }
        }
        for (AbstractInsnNode r : toRemove) {
            clinit.instructions.remove(r);
        }
        return modified;
    }

    @SuppressWarnings("unchecked")
    public static void main(String[] args) throws Exception {
        Path srcJar = null;
        Path bundlePath = null;
        Path outJar = null;
        String stripPrefix = "";
        String loaderClass = "";
        boolean keepLoader = false;
        boolean allowRemainingNative = false;

        List<String> positional = new ArrayList<>();
        for (int i = 0; i < args.length; i++) {
            switch (args[i]) {
                case "--src-jar" -> srcJar = Path.of(args[++i]);
                case "--bundle" -> bundlePath = Path.of(args[++i]);
                case "--out-jar" -> outJar = Path.of(args[++i]);
                case "--strip-prefix" -> stripPrefix = args[++i];
                case "--loader-class" -> loaderClass = args[++i];
                case "--keep-loader" -> keepLoader = true;
                case "--allow-remaining-native" -> allowRemainingNative = true;
                default -> positional.add(args[i]);
            }
        }
        if (srcJar == null && positional.size() > 0) srcJar = Path.of(positional.get(0));
        if (bundlePath == null && positional.size() > 1) bundlePath = Path.of(positional.get(1));
        if (outJar == null && positional.size() > 2) outJar = Path.of(positional.get(2));
        if (srcJar == null || bundlePath == null || outJar == null) {
            throw new IllegalArgumentException(
                    "用法: SekaiJarPatcher (--src-jar <src.jar> --bundle <bundle.jsonl> --out-jar <out.jar> | <src.jar> <bundle.jsonl> <out.jar>) "
                            + "[--strip-prefix <prefix>] [--loader-class <internal/Name>] [--keep-loader] [--allow-remaining-native]");
        }

        if (outJar.getParent() != null) {
            Files.createDirectories(outJar.getParent());
        }

        Map<String, ClassNode> classMap = new LinkedHashMap<>();
        Map<String, byte[]> resources = new LinkedHashMap<>();
        int removedSekaiEntries = 0;

        try (JarFile jf = new JarFile(srcJar.toFile())) {
            Enumeration<JarEntry> en = jf.entries();
            while (en.hasMoreElements()) {
                JarEntry je = en.nextElement();
                String name = je.getName();
                if (!stripPrefix.isEmpty() && name.startsWith(stripPrefix)) {
                    removedSekaiEntries++;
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
                    } else {
                        resources.put(name, bytes);
                    }
                }
            }
        }

        ClassHierarchy h = new ClassHierarchy(classMap);
        int removedLoaders = 0;
        int cleanedClinits = 0;
        if (!keepLoader) {
            for (ClassNode cn : classMap.values()) {
                Set<String> removedNames = new HashSet<>();
                cn.methods.removeIf(m -> {
                    if ("$sekaiLoader".equals(m.name) || isClassRegisterMethod(m)) {
                        removedNames.add(m.name);
                        return true;
                    }
                    return false;
                });
                if (!removedNames.isEmpty()) {
                    removedLoaders += removedNames.size();
                }
                if (stripClinitSekaiHook(cn, stripPrefix, loaderClass, removedNames)) {
                    cleanedClinits++;
                }
            }
        }

        int patchedMethods = 0;
        int verifyPass = 0;
        int verifyFail = 0;
        Set<String> touchedClasses = new HashSet<>();

        try (BufferedReader br = Files.newBufferedReader(bundlePath, StandardCharsets.UTF_8)) {
            String line;
            while ((line = br.readLine()) != null) {
                if (line.isBlank()) continue;
                Map<String, Object> spec = (Map<String, Object>) MiniJson.parse(line);
                String owner = (String) spec.get("owner");
                String mname = (String) spec.get("name");
                String mdesc = (String) spec.get("desc");
                ClassNode cn = classMap.get(owner);
                if (cn == null) {
                    throw new IllegalStateException("Class not found: " + owner);
                }
                MethodNode target = null;
                for (MethodNode mn : cn.methods) {
                    if (mname.equals(mn.name) && mdesc.equals(mn.desc)) {
                        target = mn;
                        break;
                    }
                }
                if (target == null) {
                    throw new IllegalStateException("Method not found: " + owner + "." + mname + mdesc);
                }
                applyMethodBundle(target, spec, h);
                target.maxLocals = Math.max(target.maxLocals, ((Number) spec.get("max_locals_hint")).intValue() + 4);
                target.maxStack = 128;
                patchedMethods++;
                touchedClasses.add(owner);
            }
        }

        int remainingNative = 0;
        int frameFail = 0;
        int writtenEntries = 0;
        try (JarOutputStream jos = new JarOutputStream(new FileOutputStream(outJar.toFile()))) {
            for (Map.Entry<String, byte[]> re : resources.entrySet()) {
                JarEntry je = new JarEntry(re.getKey());
                jos.putNextEntry(je);
                jos.write(re.getValue());
                jos.closeEntry();
                writtenEntries++;
            }
            for (ClassNode cn : classMap.values()) {
                for (MethodNode mn : cn.methods) {
                    if ((mn.access & Opcodes.ACC_NATIVE) != 0) {
                        remainingNative++;
                        System.out.println("REMAINING_NATIVE: " + cn.name + "." + mn.name + mn.desc);
                    }
                }
                byte[] outBytes;
                try {
                    ClassHierarchy.JarAwareClassWriter cw = new ClassHierarchy.JarAwareClassWriter(ClassWriter.COMPUTE_FRAMES | ClassWriter.COMPUTE_MAXS, h);
                    cn.accept(cw);
                    outBytes = cw.toByteArray();
                } catch (Throwable ex) {
                    frameFail++;
                    System.out.println("FRAME_FAIL " + cn.name + ": " + ex.getClass().getSimpleName() + ": " + ex.getMessage());
                    continue;
                }
                if (touchedClasses.contains(cn.name)) {
                    List<String> errs = new ArrayList<>();
                    verifyPass += ClassHierarchy.verifyClassMethods(outBytes, errs);
                    verifyFail += errs.size();
                    for (String e : errs) {
                        System.out.println("VERIFY_FAIL " + e);
                    }
                }
                JarEntry je = new JarEntry(cn.name + ".class");
                jos.putNextEntry(je);
                jos.write(outBytes);
                jos.closeEntry();
                writtenEntries++;
            }
        }

        System.out.printf(
                "完成合回 -> %s%n" +
                "写入条目=%d (类=%d, 资源=%d), 移除Sekai条目=%d, 移除$sekaiLoader=%d, 清理<clinit>=%d%n" +
                "还原方法=%d, BasicVerifier通过=%d, BasicVerifier失败=%d, Frame失败=%d, 剩余native=%d%n",
                outJar, writtenEntries, classMap.size(), resources.size(),
                removedSekaiEntries, removedLoaders, cleanedClinits,
                patchedMethods, verifyPass, verifyFail, frameFail, remainingNative);
        if (verifyFail > 0 || frameFail > 0 || (!allowRemainingNative && remainingNative > 0)) {
            System.exit(2);
        }
    }
}
