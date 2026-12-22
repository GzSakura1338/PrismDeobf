package io.prismdeobf.bridge;

import java.io.OutputStream;
import java.lang.reflect.Method;
import java.net.URL;
import java.net.URLClassLoader;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.zip.ZipEntry;
import java.util.zip.ZipOutputStream;

public final class DeobfuscatorMasterBridgeCli {
    public static void main(String[] args) throws Exception {
        Path bundlePath = null;
        Path outClasses = null;
        Path outJar = null;
        boolean verifyExec = false;

        for (int i = 0; i < args.length; i++) {
            switch (args[i]) {
                case "--bundle" -> bundlePath = Path.of(args[++i]);
                case "--out-classes" -> outClasses = Path.of(args[++i]);
                case "--out-jar" -> outJar = Path.of(args[++i]);
                case "--verify-exec" -> verifyExec = true;
                default -> throw new IllegalArgumentException("未知参数: " + args[i]);
            }
        }
        if (bundlePath == null || (outClasses == null && outJar == null)) {
            throw new IllegalArgumentException("用法: --bundle <lift_bundle.jsonl> (--out-classes <dir> | --out-jar <jar>) [--verify-exec]");
        }

        List<LiftBundleReader.LiftRecord> records = LiftBundleReader.readJsonl(bundlePath);
        Map<String, List<LiftBundleReader.LiftRecord>> byOwner = new LinkedHashMap<>();
        for (LiftBundleReader.LiftRecord rec : records) {
            byOwner.computeIfAbsent(rec.owner(), k -> new ArrayList<>()).add(rec);
        }

        List<String> methodErrors = new ArrayList<>();
        int verifiedMethods = 0;

        if (outJar != null) {
            if (outJar.getParent() != null) {
                Files.createDirectories(outJar.getParent());
            }
            try (OutputStream fos = Files.newOutputStream(outJar);
                 ZipOutputStream zos = new ZipOutputStream(fos)) {
                int cIdx = 0;
                for (Map.Entry<String, List<LiftBundleReader.LiftRecord>> e : byOwner.entrySet()) {
                    String owner = e.getKey();
                    int beforeErr = methodErrors.size();
                    byte[] bytes = PrismLiftEmitter.compileClassTolerant(owner, e.getValue(), methodErrors);
                    verifiedMethods += e.getValue().size() - (methodErrors.size() - beforeErr);
                    String entryName = owner.contains("\u0000") ? ("__sanitized/C" + (cIdx++) + ".class") : (owner + ".class");
                    zos.putNextEntry(new ZipEntry(entryName));
                    zos.write(bytes);
                    zos.closeEntry();
                }
            }
        } else {
            for (Map.Entry<String, List<LiftBundleReader.LiftRecord>> e : byOwner.entrySet()) {
                String owner = e.getKey();
                byte[] bytes = PrismLiftEmitter.compileClass(owner, e.getValue());
                Path target = outClasses.resolve(owner + ".class");
                Files.createDirectories(target.getParent());
                Files.write(target, bytes);
                verifiedMethods += e.getValue().size();
            }
        }

        int checked = 0;
        if (verifyExec && outClasses != null) {
            try (URLClassLoader loader = new URLClassLoader(new URL[]{outClasses.toUri().toURL()}, null)) {
                for (Map.Entry<String, List<LiftBundleReader.LiftRecord>> e : byOwner.entrySet()) {
                    Class<?> cls = Class.forName(e.getKey().replace('/', '.'), false, loader);
                    for (LiftBundleReader.LiftRecord rec : e.getValue()) {
                        Method m = findMethod(cls, rec.name(), rec.desc());
                        for (LiftBundleReader.TraceCase tc : rec.goldenTraces()) {
                            Object[] callArgs = convertArgs(m.getParameterTypes(), tc.args());
                            Object actual = m.invoke(null, callArgs);
                            if (tc.returnValue() instanceof Number expNum && actual instanceof Number actNum) {
                                if (expNum.doubleValue() != actNum.doubleValue() && expNum.longValue() != actNum.longValue()) {
                                    throw new AssertionError(
                                        rec.owner() + "." + rec.name() + tc.args()
                                            + " 不一致: expected=" + tc.returnValue() + " actual=" + actual
                                    );
                                }
                            } else if (tc.returnValue() instanceof Number expNum && actual instanceof Boolean b) {
                                long actualVal = b ? 1L : 0L;
                                if (actualVal != expNum.longValue()) {
                                    throw new AssertionError(
                                        rec.owner() + "." + rec.name() + tc.args()
                                            + " 不一致: expected=" + expNum.longValue() + " actual=" + actualVal
                                    );
                                }
                            } else if (tc.returnValue() == null ? actual != null : !String.valueOf(tc.returnValue()).equals(String.valueOf(actual))) {
                                throw new AssertionError(
                                    rec.owner() + "." + rec.name() + tc.args()
                                        + " 不一致: expected=" + tc.returnValue() + " actual=" + actual
                                );
                            }
                            checked++;
                        }
                    }
                }
            }
        }
        System.out.println(
            "BRIDGE_OK classes=" + byOwner.size()
                + " methods=" + records.size()
                + " verifiedTraces=" + checked
        );
        if (outJar != null) {
            System.out.println(
                "JAR_VERIFY verifiedMethods=" + verifiedMethods
                    + " failedMethods=" + methodErrors.size()
            );
        }
        for (String err : methodErrors) {
            System.out.println("VERIFY_ERR " + err);
        }
        if (!methodErrors.isEmpty()) {
            System.exit(1);
        }
    }

    private static Method findMethod(Class<?> cls, String name, String desc) {
        for (Method m : cls.getDeclaredMethods()) {
            if (m.getName().equals(name)) {
                return m;
            }
        }
        throw new IllegalStateException("找不到生成方法: " + cls.getName() + "." + name + desc);
    }

    private static Object[] convertArgs(Class<?>[] paramTypes, List<Object> raw) {
        Object[] out = new Object[paramTypes.length];
        for (int i = 0; i < paramTypes.length; i++) {
            Object item = raw.get(i);
            if (paramTypes[i] == int.class) out[i] = ((Number) item).intValue();
            else if (paramTypes[i] == long.class) out[i] = ((Number) item).longValue();
            else if (paramTypes[i] == short.class) out[i] = ((Number) item).shortValue();
            else if (paramTypes[i] == byte.class) out[i] = ((Number) item).byteValue();
            else if (paramTypes[i] == char.class) out[i] = (char) ((Number) item).intValue();
            else if (paramTypes[i] == float.class) out[i] = ((Number) item).floatValue();
            else if (paramTypes[i] == double.class) out[i] = ((Number) item).doubleValue();
            else if (paramTypes[i] == boolean.class) out[i] = item instanceof Boolean b ? b : ((Number) item).intValue() != 0;
            else out[i] = item;
        }
        return out;
    }
}
