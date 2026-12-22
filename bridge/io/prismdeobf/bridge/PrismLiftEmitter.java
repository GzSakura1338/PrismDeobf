package io.prismdeobf.bridge;

import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.function.Predicate;

import org.objectweb.asm.ClassReader;
import org.objectweb.asm.ClassWriter;
import org.objectweb.asm.Handle;
import org.objectweb.asm.Opcodes;
import org.objectweb.asm.Type;
import org.objectweb.asm.tree.ClassNode;
import org.objectweb.asm.tree.FieldInsnNode;
import org.objectweb.asm.tree.IincInsnNode;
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
import org.objectweb.asm.tree.analysis.Analyzer;
import org.objectweb.asm.tree.analysis.BasicValue;
import org.objectweb.asm.tree.analysis.BasicVerifier;

public final class PrismLiftEmitter {
    private PrismLiftEmitter() {}

    private static final class SafeClassWriter extends ClassWriter {
        SafeClassWriter(int flags) {
            super(flags);
        }

        @Override
        protected String getCommonSuperClass(String type1, String type2) {
            try {
                return super.getCommonSuperClass(type1, type2);
            } catch (Throwable ignored) {
                return "java/lang/Object";
            }
        }
    }

    public static MethodNode buildMethod(LiftBundleReader.LiftRecord record) {
        return buildMethod(record, null);
    }

    public static MethodNode buildMethod(LiftBundleReader.LiftRecord record, Predicate<String> isInterfaceFn) {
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
                    case "NOP" -> list.add(new InsnNode(Opcodes.NOP));
                    case "LABEL" -> list.add(labels.get(String.valueOf(ins.get("label"))));
                    case "ACONST_NULL" -> list.add(new InsnNode(Opcodes.ACONST_NULL));
                    case "ICONST_M1" -> list.add(new InsnNode(Opcodes.ICONST_M1));
                    case "ICONST_0" -> list.add(new InsnNode(Opcodes.ICONST_0));
                    case "ICONST_1" -> list.add(new InsnNode(Opcodes.ICONST_1));
                    case "ICONST_2" -> list.add(new InsnNode(Opcodes.ICONST_2));
                    case "ICONST_3" -> list.add(new InsnNode(Opcodes.ICONST_3));
                    case "ICONST_4" -> list.add(new InsnNode(Opcodes.ICONST_4));
                    case "ICONST_5" -> list.add(new InsnNode(Opcodes.ICONST_5));
                    case "LCONST_0" -> list.add(new InsnNode(Opcodes.LCONST_0));
                    case "LCONST_1" -> list.add(new InsnNode(Opcodes.LCONST_1));
                    case "FCONST_0" -> list.add(new InsnNode(Opcodes.FCONST_0));
                    case "FCONST_1" -> list.add(new InsnNode(Opcodes.FCONST_1));
                    case "FCONST_2" -> list.add(new InsnNode(Opcodes.FCONST_2));
                    case "DCONST_0" -> list.add(new InsnNode(Opcodes.DCONST_0));
                    case "DCONST_1" -> list.add(new InsnNode(Opcodes.DCONST_1));
                    case "LDC_I" -> pushInt(list, ((Number) ins.get("value")).intValue());
                    case "LDC_J" -> list.add(new LdcInsnNode(((Number) ins.get("value")).longValue()));
                    case "LDC_F" -> list.add(new LdcInsnNode(((Number) ins.get("value")).floatValue()));
                    case "LDC_F_BITS" -> list.add(new LdcInsnNode(Float.intBitsToFloat(((Number) ins.get("value")).intValue())));
                    case "LDC_D" -> list.add(new LdcInsnNode(((Number) ins.get("value")).doubleValue()));
                    case "LDC_D_BITS" -> list.add(new LdcInsnNode(Double.longBitsToDouble(((Number) ins.get("value")).longValue())));
                    case "LDC_S" -> list.add(new LdcInsnNode(String.valueOf(ins.get("value"))));
                    case "LDC_CLASS" -> {
                        String d = String.valueOf(ins.get("desc"));
                        Type t = (d.startsWith("[") || (d.startsWith("L") && d.endsWith(";")))
                            ? Type.getType(d)
                            : Type.getObjectType(d);
                        list.add(new LdcInsnNode(t));
                    }
                    case "DUP" -> list.add(new InsnNode(Opcodes.DUP));
                    case "DUP_X1" -> list.add(new InsnNode(Opcodes.DUP_X1));
                    case "DUP_X2" -> list.add(new InsnNode(Opcodes.DUP_X2));
                    case "DUP2" -> list.add(new InsnNode(Opcodes.DUP2));
                    case "DUP2_X1" -> list.add(new InsnNode(Opcodes.DUP2_X1));
                    case "DUP2_X2" -> list.add(new InsnNode(Opcodes.DUP2_X2));
                    case "POP" -> list.add(new InsnNode(Opcodes.POP));
                    case "POP2" -> list.add(new InsnNode(Opcodes.POP2));
                    case "SWAP" -> list.add(new InsnNode(Opcodes.SWAP));
                    case "IINC" -> list.add(new IincInsnNode(intOf(ins, "var"), intOf(ins, "incr")));
                    case "MONITORENTER" -> list.add(new InsnNode(Opcodes.MONITORENTER));
                    case "MONITOREXIT" -> list.add(new InsnNode(Opcodes.MONITOREXIT));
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
                    case "FADD" -> list.add(new InsnNode(Opcodes.FADD));
                    case "DADD" -> list.add(new InsnNode(Opcodes.DADD));
                    case "ISUB" -> list.add(new InsnNode(Opcodes.ISUB));
                    case "LSUB" -> list.add(new InsnNode(Opcodes.LSUB));
                    case "FSUB" -> list.add(new InsnNode(Opcodes.FSUB));
                    case "DSUB" -> list.add(new InsnNode(Opcodes.DSUB));
                    case "IMUL" -> list.add(new InsnNode(Opcodes.IMUL));
                    case "LMUL" -> list.add(new InsnNode(Opcodes.LMUL));
                    case "FMUL" -> list.add(new InsnNode(Opcodes.FMUL));
                    case "DMUL" -> list.add(new InsnNode(Opcodes.DMUL));
                    case "IDIV" -> list.add(new InsnNode(Opcodes.IDIV));
                    case "LDIV" -> list.add(new InsnNode(Opcodes.LDIV));
                    case "FDIV" -> list.add(new InsnNode(Opcodes.FDIV));
                    case "DDIV" -> list.add(new InsnNode(Opcodes.DDIV));
                    case "IREM" -> list.add(new InsnNode(Opcodes.IREM));
                    case "LREM" -> list.add(new InsnNode(Opcodes.LREM));
                    case "FREM" -> list.add(new InsnNode(Opcodes.FREM));
                    case "DREM" -> list.add(new InsnNode(Opcodes.DREM));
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
                    case "FNEG" -> list.add(new InsnNode(Opcodes.FNEG));
                    case "DNEG" -> list.add(new InsnNode(Opcodes.DNEG));
                    case "I2L" -> list.add(new InsnNode(Opcodes.I2L));
                    case "L2I" -> list.add(new InsnNode(Opcodes.L2I));
                    case "I2B" -> list.add(new InsnNode(Opcodes.I2B));
                    case "I2S" -> list.add(new InsnNode(Opcodes.I2S));
                    case "I2C" -> list.add(new InsnNode(Opcodes.I2C));
                    case "I2F" -> list.add(new InsnNode(Opcodes.I2F));
                    case "I2D" -> list.add(new InsnNode(Opcodes.I2D));
                    case "L2F" -> list.add(new InsnNode(Opcodes.L2F));
                    case "L2D" -> list.add(new InsnNode(Opcodes.L2D));
                    case "F2I" -> list.add(new InsnNode(Opcodes.F2I));
                    case "F2L" -> list.add(new InsnNode(Opcodes.F2L));
                    case "F2D" -> list.add(new InsnNode(Opcodes.F2D));
                    case "D2I" -> list.add(new InsnNode(Opcodes.D2I));
                    case "D2L" -> list.add(new InsnNode(Opcodes.D2L));
                    case "D2F" -> list.add(new InsnNode(Opcodes.D2F));
                    case "LCMP" -> list.add(new InsnNode(Opcodes.LCMP));
                    case "FCMPL" -> list.add(new InsnNode(Opcodes.FCMPL));
                    case "FCMPG" -> list.add(new InsnNode(Opcodes.FCMPG));
                    case "DCMPL" -> list.add(new InsnNode(Opcodes.DCMPL));
                    case "DCMPG" -> list.add(new InsnNode(Opcodes.DCMPG));
                    case "NEW" -> list.add(new TypeInsnNode(Opcodes.NEW, String.valueOf(ins.get("owner"))));
                    case "CHECKCAST" -> list.add(new TypeInsnNode(Opcodes.CHECKCAST, String.valueOf(ins.get("desc"))));
                    case "INSTANCEOF" -> list.add(new TypeInsnNode(Opcodes.INSTANCEOF, String.valueOf(ins.get("desc"))));
                    case "ANEWARRAY" -> list.add(new TypeInsnNode(Opcodes.ANEWARRAY, String.valueOf(ins.get("desc"))));
                    case "NEWARRAY" -> list.add(new IntInsnNode(Opcodes.NEWARRAY, intOf(ins, "atype")));
                    case "MULTIANEWARRAY" -> list.add(new MultiANewArrayInsnNode(String.valueOf(ins.get("desc")), intOf(ins, "dims")));
                    case "ARRAYLENGTH" -> list.add(new InsnNode(Opcodes.ARRAYLENGTH));
                    case "IALOAD" -> list.add(new InsnNode(Opcodes.IALOAD));
                    case "IASTORE" -> list.add(new InsnNode(Opcodes.IASTORE));
                    case "LALOAD" -> list.add(new InsnNode(Opcodes.LALOAD));
                    case "LASTORE" -> list.add(new InsnNode(Opcodes.LASTORE));
                    case "FALOAD" -> list.add(new InsnNode(Opcodes.FALOAD));
                    case "FASTORE" -> list.add(new InsnNode(Opcodes.FASTORE));
                    case "DALOAD" -> list.add(new InsnNode(Opcodes.DALOAD));
                    case "DASTORE" -> list.add(new InsnNode(Opcodes.DASTORE));
                    case "BALOAD" -> list.add(new InsnNode(Opcodes.BALOAD));
                    case "BASTORE" -> list.add(new InsnNode(Opcodes.BASTORE));
                    case "CALOAD" -> list.add(new InsnNode(Opcodes.CALOAD));
                    case "CASTORE" -> list.add(new InsnNode(Opcodes.CASTORE));
                    case "SALOAD" -> list.add(new InsnNode(Opcodes.SALOAD));
                    case "SASTORE" -> list.add(new InsnNode(Opcodes.SASTORE));
                    case "AALOAD" -> list.add(new InsnNode(Opcodes.AALOAD));
                    case "AASTORE" -> list.add(new InsnNode(Opcodes.AASTORE));
                    case "GETSTATIC" -> list.add(new FieldInsnNode(Opcodes.GETSTATIC, String.valueOf(ins.get("owner")), String.valueOf(ins.get("name")), String.valueOf(ins.get("desc"))));
                    case "PUTSTATIC" -> list.add(new FieldInsnNode(Opcodes.PUTSTATIC, String.valueOf(ins.get("owner")), String.valueOf(ins.get("name")), String.valueOf(ins.get("desc"))));
                    case "GETFIELD" -> list.add(new FieldInsnNode(Opcodes.GETFIELD, String.valueOf(ins.get("owner")), String.valueOf(ins.get("name")), String.valueOf(ins.get("desc"))));
                    case "PUTFIELD" -> list.add(new FieldInsnNode(Opcodes.PUTFIELD, String.valueOf(ins.get("owner")), String.valueOf(ins.get("name")), String.valueOf(ins.get("desc"))));
                    case "GOTO" -> list.add(new JumpInsnNode(Opcodes.GOTO, requireLabel(labels, ins, "target")));
                    case "IFEQ" -> list.add(new JumpInsnNode(Opcodes.IFEQ, requireLabel(labels, ins, "target")));
                    case "IFNE" -> list.add(new JumpInsnNode(Opcodes.IFNE, requireLabel(labels, ins, "target")));
                    case "IFLT" -> list.add(new JumpInsnNode(Opcodes.IFLT, requireLabel(labels, ins, "target")));
                    case "IFLE" -> list.add(new JumpInsnNode(Opcodes.IFLE, requireLabel(labels, ins, "target")));
                    case "IFGT" -> list.add(new JumpInsnNode(Opcodes.IFGT, requireLabel(labels, ins, "target")));
                    case "IFGE" -> list.add(new JumpInsnNode(Opcodes.IFGE, requireLabel(labels, ins, "target")));
                    case "IFNULL" -> list.add(new JumpInsnNode(Opcodes.IFNULL, requireLabel(labels, ins, "target")));
                    case "IFNONNULL" -> list.add(new JumpInsnNode(Opcodes.IFNONNULL, requireLabel(labels, ins, "target")));
                    case "IF_ICMPEQ" -> list.add(new JumpInsnNode(Opcodes.IF_ICMPEQ, requireLabel(labels, ins, "target")));
                    case "IF_ICMPNE" -> list.add(new JumpInsnNode(Opcodes.IF_ICMPNE, requireLabel(labels, ins, "target")));
                    case "IF_ICMPLT" -> list.add(new JumpInsnNode(Opcodes.IF_ICMPLT, requireLabel(labels, ins, "target")));
                    case "IF_ICMPLE" -> list.add(new JumpInsnNode(Opcodes.IF_ICMPLE, requireLabel(labels, ins, "target")));
                    case "IF_ICMPGT" -> list.add(new JumpInsnNode(Opcodes.IF_ICMPGT, requireLabel(labels, ins, "target")));
                    case "IF_ICMPGE" -> list.add(new JumpInsnNode(Opcodes.IF_ICMPGE, requireLabel(labels, ins, "target")));
                    case "IF_ACMPEQ" -> list.add(new JumpInsnNode(Opcodes.IF_ACMPEQ, requireLabel(labels, ins, "target")));
                    case "IF_ACMPNE" -> list.add(new JumpInsnNode(Opcodes.IF_ACMPNE, requireLabel(labels, ins, "target")));
                    case "LOOKUPSWITCH" -> {
                        @SuppressWarnings("unchecked")
                        List<Number> rawKeys = (List<Number>) ins.get("keys");
                        @SuppressWarnings("unchecked")
                        List<String> rawTgts = (List<String>) ins.get("targets");
                        int[] keys = rawKeys.stream().mapToInt(Number::intValue).toArray();
                        LabelNode[] tgts = rawTgts.stream().map(k -> labels.computeIfAbsent(k, x -> new LabelNode())).toArray(LabelNode[]::new);
                        list.add(new LookupSwitchInsnNode(requireLabel(labels, ins, "default"), keys, tgts));
                    }
                    case "TABLESWITCH" -> {
                        @SuppressWarnings("unchecked")
                        List<String> rawTgts = (List<String>) ins.get("targets");
                        LabelNode[] tgts = rawTgts.stream().map(k -> labels.computeIfAbsent(k, x -> new LabelNode())).toArray(LabelNode[]::new);
                        list.add(new TableSwitchInsnNode(intOf(ins, "min"), intOf(ins, "max"), requireLabel(labels, ins, "default"), tgts));
                    }
                    case "INVOKEDYNAMIC" -> {
                        String bsmOwner = String.valueOf(ins.get("bsmOwner"));
                        boolean bsmItf = isInterfaceFn != null && isInterfaceFn.test(bsmOwner);
                        Handle bsm = new Handle(
                            Opcodes.H_INVOKESTATIC,
                            bsmOwner,
                            String.valueOf(ins.get("bsmName")),
                            String.valueOf(ins.get("bsmDesc")),
                            bsmItf
                        );
                        @SuppressWarnings("unchecked")
                        List<Object> rawArgs = (List<Object>) ins.getOrDefault("bsmArgs", List.of());
                        Object[] bsmArgs = new Object[rawArgs.size()];
                        for (int k = 0; k < rawArgs.size(); k++) {
                            bsmArgs[k] = decodeBsmArg(rawArgs.get(k), isInterfaceFn);
                        }
                        list.add(new InvokeDynamicInsnNode(
                            String.valueOf(ins.get("name")),
                            String.valueOf(ins.get("desc")),
                            bsm,
                            bsmArgs
                        ));
                    }
                    case "INVOKESTATIC" -> list.add(new MethodInsnNode(
                        Opcodes.INVOKESTATIC,
                        String.valueOf(ins.get("owner")),
                        String.valueOf(ins.get("name")),
                        String.valueOf(ins.get("desc")),
                        Boolean.TRUE.equals(ins.get("itf"))
                    ));
                    case "INVOKEVIRTUAL" -> list.add(new MethodInsnNode(
                        Opcodes.INVOKEVIRTUAL,
                        String.valueOf(ins.get("owner")),
                        String.valueOf(ins.get("name")),
                        String.valueOf(ins.get("desc")),
                        false
                    ));
                    case "INVOKESPECIAL" -> list.add(new MethodInsnNode(
                        Opcodes.INVOKESPECIAL,
                        String.valueOf(ins.get("owner")),
                        String.valueOf(ins.get("name")),
                        String.valueOf(ins.get("desc")),
                        Boolean.TRUE.equals(ins.get("itf"))
                    ));
                    case "INVOKEINTERFACE" -> list.add(new MethodInsnNode(
                        Opcodes.INVOKEINTERFACE,
                        String.valueOf(ins.get("owner")),
                        String.valueOf(ins.get("name")),
                        String.valueOf(ins.get("desc")),
                        true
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

        for (LiftBundleReader.TryCatch tc : record.tryCatches()) {
            LabelNode s = labels.get(tc.start());
            LabelNode e = labels.get(tc.end());
            LabelNode h = labels.get(tc.handler());
            if (s != null && e != null && h != null) {
                mn.tryCatchBlocks.add(new TryCatchBlockNode(s, e, h, tc.type()));
            }
        }
        return mn;
    }

    public static void applyToClassNode(ClassNode cn, LiftBundleReader.LiftRecord record) throws Exception {
        MethodNode lifted = buildMethod(record);
        ClassWriter probe = new SafeClassWriter(ClassWriter.COMPUTE_FRAMES | ClassWriter.COMPUTE_MAXS);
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
        ClassWriter cw = new SafeClassWriter(ClassWriter.COMPUTE_FRAMES | ClassWriter.COMPUTE_MAXS);
        cn.accept(cw);
        return cw.toByteArray();
    }

    public static byte[] compileClassTolerant(String owner, List<LiftBundleReader.LiftRecord> records, List<String> errors) throws Exception {
        ClassNode cn = new ClassNode();
        cn.visit(Opcodes.V17, Opcodes.ACC_PUBLIC | Opcodes.ACC_SUPER, owner, null, "java/lang/Object", null);
        for (LiftBundleReader.LiftRecord rec : records) {
            try {
                applyToClassNode(cn, rec);
            } catch (Throwable ex) {
                errors.add(owner + "." + rec.name() + rec.desc() + ": " + ex.getClass().getSimpleName() + ": " + ex.getMessage());
            }
        }
        ClassWriter cw = new SafeClassWriter(ClassWriter.COMPUTE_FRAMES | ClassWriter.COMPUTE_MAXS);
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

    private static Object decodeBsmArg(Object raw, Predicate<String> isInterfaceFn) {
        if (raw instanceof List<?> lst && !lst.isEmpty()) {
            String kind = String.valueOf(lst.get(0));
            return switch (kind) {
                case "str" -> lst.size() > 1 && lst.get(1) != null ? String.valueOf(lst.get(1)) : "";
                case "mt" -> Type.getMethodType(String.valueOf(lst.get(1)));
                case "mh" -> {
                    String tagName = String.valueOf(lst.get(1));
                    int tag = switch (tagName) {
                        case "H_GETFIELD" -> Opcodes.H_GETFIELD;
                        case "H_GETSTATIC" -> Opcodes.H_GETSTATIC;
                        case "H_PUTFIELD" -> Opcodes.H_PUTFIELD;
                        case "H_PUTSTATIC" -> Opcodes.H_PUTSTATIC;
                        case "H_INVOKEVIRTUAL" -> Opcodes.H_INVOKEVIRTUAL;
                        case "H_INVOKESTATIC" -> Opcodes.H_INVOKESTATIC;
                        case "H_INVOKESPECIAL" -> Opcodes.H_INVOKESPECIAL;
                        case "H_NEWINVOKESPECIAL" -> Opcodes.H_NEWINVOKESPECIAL;
                        case "H_INVOKEINTERFACE" -> Opcodes.H_INVOKEINTERFACE;
                        default -> throw new IllegalArgumentException("未知的方法句柄类型: " + tagName);
                    };
                    String owner = String.valueOf(lst.get(2));
                    String name = String.valueOf(lst.get(3));
                    String desc = String.valueOf(lst.get(4));
                    boolean itf = tag == Opcodes.H_INVOKEINTERFACE || (isInterfaceFn != null && isInterfaceFn.test(owner));
                    yield new Handle(tag, owner, name, desc, itf);
                }
                default -> throw new IllegalArgumentException("未知的 BSM 参数类型: " + kind);
            };
        }
        return raw;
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
