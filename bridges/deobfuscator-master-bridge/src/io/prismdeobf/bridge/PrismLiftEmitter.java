package io.prismdeobf.bridge;

import java.util.HashMap;
import java.util.List;
import java.util.Map;

import org.objectweb.asm.ClassReader;
import org.objectweb.asm.ClassWriter;
import org.objectweb.asm.Opcodes;
import org.objectweb.asm.tree.ClassNode;
import org.objectweb.asm.tree.InsnList;
import org.objectweb.asm.tree.InsnNode;
import org.objectweb.asm.tree.IntInsnNode;
import org.objectweb.asm.tree.JumpInsnNode;
import org.objectweb.asm.tree.LabelNode;
import org.objectweb.asm.tree.LdcInsnNode;
import org.objectweb.asm.tree.LookupSwitchInsnNode;
import org.objectweb.asm.tree.MethodInsnNode;
import org.objectweb.asm.tree.MethodNode;
import org.objectweb.asm.tree.VarInsnNode;
import org.objectweb.asm.tree.analysis.Analyzer;
import org.objectweb.asm.tree.analysis.BasicValue;
import org.objectweb.asm.tree.analysis.BasicVerifier;

public final class PrismLiftEmitter {
    private PrismLiftEmitter() {}

    public static MethodNode buildMethod(LiftBundleReader.LiftRecord record) {
        int access = record.access() & ~Opcodes.ACC_NATIVE;
        MethodNode mn = new MethodNode(access, record.name(), record.desc(), null, null);
        Map<String, LabelNode> labels = new HashMap<>();

        for (Map<String, Object> blk : record.blocks()) {
            String lbl = String.valueOf(blk.get("label"));
            labels.computeIfAbsent(lbl, k -> new LabelNode());
            @SuppressWarnings("unchecked")
            List<Map<String, Object>> insns = (List<Map<String, Object>>) blk.get("insns");
            for (Map<String, Object> ins : insns) {
                if ("LABEL".equals(ins.get("op"))) {
                    labels.computeIfAbsent(String.valueOf(ins.get("label")), k -> new LabelNode());
                }
            }
        }

        InsnList list = mn.instructions;
        for (Map<String, Object> blk : record.blocks()) {
            list.add(labels.get(String.valueOf(blk.get("label"))));
            @SuppressWarnings("unchecked")
            List<Map<String, Object>> insns = (List<Map<String, Object>>) blk.get("insns");
            for (Map<String, Object> ins : insns) {
                String op = String.valueOf(ins.get("op"));
                switch (op) {
                    case "LABEL" -> list.add(labels.get(String.valueOf(ins.get("label"))));
                    case "ACONST_NULL" -> list.add(new InsnNode(Opcodes.ACONST_NULL));
                    case "ICONST_0" -> list.add(new InsnNode(Opcodes.ICONST_0));
                    case "ICONST_1" -> list.add(new InsnNode(Opcodes.ICONST_1));
                    case "LDC_I" -> pushInt(list, ((Number) ins.get("value")).intValue());
                    case "LDC_J" -> list.add(new LdcInsnNode(((Number) ins.get("value")).longValue()));
                    case "LDC_F" -> list.add(new LdcInsnNode(((Number) ins.get("value")).floatValue()));
                    case "LDC_D" -> list.add(new LdcInsnNode(((Number) ins.get("value")).doubleValue()));
                    case "LDC_S" -> list.add(new LdcInsnNode(String.valueOf(ins.get("value"))));
                    case "ILOAD" -> list.add(new VarInsnNode(Opcodes.ILOAD, intOf(ins, "var")));
                    case "LLOAD" -> list.add(new VarInsnNode(Opcodes.LLOAD, intOf(ins, "var")));
                    case "FLOAD" -> list.add(new VarInsnNode(Opcodes.FLOAD, intOf(ins, "var")));
                    case "DLOAD" -> list.add(new VarInsnNode(Opcodes.DLOAD, intOf(ins, "var")));
                    case "ALOAD" -> list.add(new VarInsnNode(Opcodes.ALOAD, intOf(ins, "var")));
                    case "ISTORE" -> list.add(new VarInsnNode(Opcodes.ISTORE, intOf(ins, "var")));
                    case "LSTORE" -> list.add(new VarInsnNode(Opcodes.LSTORE, intOf(ins, "var")));
                    case "FSTORE" -> list.add(new VarInsnNode(Opcodes.FSTORE, intOf(ins, "var")));
                    case "DSTORE" -> list.add(new VarInsnNode(Opcodes.DSTORE, intOf(ins, "var")));
                    case "ASTORE" -> list.add(new VarInsnNode(Opcodes.ASTORE, intOf(ins, "var")));
                    case "IADD" -> list.add(new InsnNode(Opcodes.IADD));
                    case "LADD" -> list.add(new InsnNode(Opcodes.LADD));
                    case "ISUB" -> list.add(new InsnNode(Opcodes.ISUB));
                    case "LSUB" -> list.add(new InsnNode(Opcodes.LSUB));
                    case "IMUL" -> list.add(new InsnNode(Opcodes.IMUL));
                    case "LMUL" -> list.add(new InsnNode(Opcodes.LMUL));
                    case "IDIV" -> list.add(new InsnNode(Opcodes.IDIV));
                    case "LDIV" -> list.add(new InsnNode(Opcodes.LDIV));
                    case "IREM" -> list.add(new InsnNode(Opcodes.IREM));
                    case "LREM" -> list.add(new InsnNode(Opcodes.LREM));
                    case "IAND" -> list.add(new InsnNode(Opcodes.IAND));
                    case "LAND" -> list.add(new InsnNode(Opcodes.LAND));
                    case "IOR" -> list.add(new InsnNode(Opcodes.IOR));
                    case "LOR" -> list.add(new InsnNode(Opcodes.LOR));
                    case "IXOR" -> list.add(new InsnNode(Opcodes.IXOR));
                    case "LXOR" -> list.add(new InsnNode(Opcodes.LXOR));
                    case "ISHL" -> list.add(new InsnNode(Opcodes.ISHL));
                    case "LSHL" -> list.add(new InsnNode(Opcodes.LSHL));
                    case "ISHR" -> list.add(new InsnNode(Opcodes.ISHR));
                    case "LSHR" -> list.add(new InsnNode(Opcodes.LSHR));
                    case "IUSHR" -> list.add(new InsnNode(Opcodes.IUSHR));
                    case "LUSHR" -> list.add(new InsnNode(Opcodes.LUSHR));
                    case "INEG" -> list.add(new InsnNode(Opcodes.INEG));
                    case "LNEG" -> list.add(new InsnNode(Opcodes.LNEG));
                    case "I2L" -> list.add(new InsnNode(Opcodes.I2L));
                    case "L2I" -> list.add(new InsnNode(Opcodes.L2I));
                    case "I2B" -> list.add(new InsnNode(Opcodes.I2B));
                    case "I2S" -> list.add(new InsnNode(Opcodes.I2S));
                    case "LCMP" -> list.add(new InsnNode(Opcodes.LCMP));
                    case "GOTO" -> list.add(new JumpInsnNode(Opcodes.GOTO, requireLabel(labels, ins, "target")));
                    case "IFEQ" -> list.add(new JumpInsnNode(Opcodes.IFEQ, requireLabel(labels, ins, "target")));
                    case "IFNE" -> list.add(new JumpInsnNode(Opcodes.IFNE, requireLabel(labels, ins, "target")));
                    case "IFLT" -> list.add(new JumpInsnNode(Opcodes.IFLT, requireLabel(labels, ins, "target")));
                    case "IFLE" -> list.add(new JumpInsnNode(Opcodes.IFLE, requireLabel(labels, ins, "target")));
                    case "IFGT" -> list.add(new JumpInsnNode(Opcodes.IFGT, requireLabel(labels, ins, "target")));
                    case "IFGE" -> list.add(new JumpInsnNode(Opcodes.IFGE, requireLabel(labels, ins, "target")));
                    case "IF_ICMPEQ" -> list.add(new JumpInsnNode(Opcodes.IF_ICMPEQ, requireLabel(labels, ins, "target")));
                    case "IF_ICMPNE" -> list.add(new JumpInsnNode(Opcodes.IF_ICMPNE, requireLabel(labels, ins, "target")));
                    case "IF_ICMPLT" -> list.add(new JumpInsnNode(Opcodes.IF_ICMPLT, requireLabel(labels, ins, "target")));
                    case "IF_ICMPLE" -> list.add(new JumpInsnNode(Opcodes.IF_ICMPLE, requireLabel(labels, ins, "target")));
                    case "IF_ICMPGT" -> list.add(new JumpInsnNode(Opcodes.IF_ICMPGT, requireLabel(labels, ins, "target")));
                    case "IF_ICMPGE" -> list.add(new JumpInsnNode(Opcodes.IF_ICMPGE, requireLabel(labels, ins, "target")));
                    case "LOOKUPSWITCH" -> {
                        @SuppressWarnings("unchecked")
                        List<Number> rawKeys = (List<Number>) ins.get("keys");
                        @SuppressWarnings("unchecked")
                        List<String> rawTgts = (List<String>) ins.get("targets");
                        int[] keys = rawKeys.stream().mapToInt(Number::intValue).toArray();
                        LabelNode[] tgts = rawTgts.stream().map(k -> labels.computeIfAbsent(k, x -> new LabelNode())).toArray(LabelNode[]::new);
                        list.add(new LookupSwitchInsnNode(requireLabel(labels, ins, "default"), keys, tgts));
                    }
                    case "INVOKESTATIC" -> list.add(new MethodInsnNode(
                        Opcodes.INVOKESTATIC,
                        String.valueOf(ins.get("owner")),
                        String.valueOf(ins.get("name")),
                        String.valueOf(ins.get("desc")),
                        false
                    ));
                    case "RETURN" -> list.add(new InsnNode(Opcodes.RETURN));
                    case "IRETURN" -> list.add(new InsnNode(Opcodes.IRETURN));
                    case "LRETURN" -> list.add(new InsnNode(Opcodes.LRETURN));
                    case "FRETURN" -> list.add(new InsnNode(Opcodes.FRETURN));
                    case "DRETURN" -> list.add(new InsnNode(Opcodes.DRETURN));
                    case "ARETURN" -> list.add(new InsnNode(Opcodes.ARETURN));
                    case "ATHROW" -> list.add(new InsnNode(Opcodes.ATHROW));
                    default -> throw new IllegalArgumentException("未知的 prism.lift.v1 指令: " + op);
                }
            }
        }
        return mn;
    }

    public static void applyToClassNode(ClassNode cn, LiftBundleReader.LiftRecord record) throws Exception {
        MethodNode lifted = buildMethod(record);
        // 试编译 + BasicVerifier 双重校验（确保不爆 64KB 且指令栈合法）
        ClassWriter probe = new ClassWriter(ClassWriter.COMPUTE_FRAMES | ClassWriter.COMPUTE_MAXS);
        probe.visit(Opcodes.V17, Opcodes.ACC_PUBLIC, cn.name, null, "java/lang/Object", null);
        lifted.accept(probe);
        probe.visitEnd();
        byte[] probeBytes = probe.toByteArray();

        ClassNode probeCn = new ClassNode();
        new ClassReader(probeBytes).accept(probeCn, 0);
        MethodNode verified = probeCn.methods.get(0);
        Analyzer<BasicValue> analyzer = new Analyzer<>(new BasicVerifier());
        analyzer.analyze(cn.name, verified);

        cn.methods.removeIf(m -> m.name.equals(record.name()) && m.desc.equals(record.desc()));
        cn.methods.add(lifted);
    }

    public static byte[] compileClass(String owner, List<LiftBundleReader.LiftRecord> records) throws Exception {
        ClassNode cn = new ClassNode();
        cn.visit(Opcodes.V17, Opcodes.ACC_PUBLIC | Opcodes.ACC_SUPER, owner, null, "java/lang/Object", null);
        for (LiftBundleReader.LiftRecord rec : records) {
            applyToClassNode(cn, rec);
        }
        ClassWriter cw = new ClassWriter(ClassWriter.COMPUTE_FRAMES | ClassWriter.COMPUTE_MAXS);
        cn.accept(cw);
        return cw.toByteArray();
    }

    private static void pushInt(InsnList list, int val) {
        if (val >= -1 && val <= 5) {
            list.add(new InsnNode(Opcodes.ICONST_0 + val));
        } else if (val >= Byte.MIN_VALUE && val <= Byte.MAX_VALUE) {
            list.add(new IntInsnNode(Opcodes.BIPUSH, val));
        } else if (val >= Short.MIN_VALUE && val <= Short.MAX_VALUE) {
            list.add(new IntInsnNode(Opcodes.SIPUSH, val));
        } else {
            list.add(new LdcInsnNode(val));
        }
    }

    private static int intOf(Map<String, Object> ins, String key) {
        return ((Number) ins.get(key)).intValue();
    }

    private static LabelNode requireLabel(Map<String, LabelNode> labels, Map<String, Object> ins, String key) {
        String name = String.valueOf(ins.get(key));
        LabelNode ln = labels.get(name);
        if (ln == null) {
            throw new IllegalArgumentException("未定义的跳转标签: " + name);
        }
        return ln;
    }
}
