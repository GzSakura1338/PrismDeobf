package io.prismdeobf.bridge;

import java.lang.reflect.Method;
import java.net.URL;
import java.net.URLClassLoader;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

public final class DeobfuscatorMasterBridgeCli {
    public static void main(String[] args) throws Exception {
        Path bundlePath = null;
        Path outClasses = null;
        boolean verifyExec = false;

        for (int i = 0; i < args.length; i++) {
            switch (args[i]) {
                case "--bundle" -> bundlePath = Path.of(args[++i]);
                case "--out-classes" -> outClasses = Path.of(args[++i]);
                case "--verify-exec" -> verifyExec = true;
                default -> throw new IllegalArgumentException("未知参数: " + args[i]);
            }
        }
        if (bundlePath == null || outClasses == null) {
            throw new IllegalArgumentException("用法: --bundle <lift_bundle.jsonl> --out-classes <dir> [--verify-exec]");
        }

        List<LiftBundleReader.LiftRecord> records = LiftBundleReader.readJsonl(bundlePath);
        Map<String, List<LiftBundleReader.LiftRecord>> byOwner = new LinkedHashMap<>();
        for (LiftBundleReader.LiftRecord rec : records) {
            byOwner.computeIfAbsent(rec.owner(), k -> new ArrayList<>()).add(rec);
        }

        for (Map.Entry<String, List<LiftBundleReader.LiftRecord>> e : byOwner.entrySet()) {
            String owner = e.getKey();
            byte[] bytes = PrismLiftEmitter.compileClass(owner, e.getValue());
            Path target = outClasses.resolve(owner + ".class");
            Files.createDirectories(target.getParent());
            Files.write(target, bytes);
        }

        int checked = 0;
        if (verifyExec) {
            try (URLClassLoader loader = new URLClassLoader(new URL[]{outClasses.toUri().toURL()}, null)) {
                for (Map.Entry<String, List<LiftBundleReader.LiftRecord>> e : byOwner.entrySet()) {
                    Class<?> cls = Class.forName(e.getKey().replace('/', '.'), false, loader);
                    for (LiftBundleReader.LiftRecord rec : e.getValue()) {
                        Method m = findMethod(cls, rec.name(), rec.desc());
                        for (LiftBundleReader.TraceCase tc : rec.goldenTraces()) {
                            Object[] callArgs = convertArgs(m.getParameterTypes(), tc.args());
                            Object actual = m.invoke(null, callArgs);
                            long expectedVal = ((Number) tc.returnValue()).longValue();
                            long actualVal = actual instanceof Boolean b ? (b ? 1L : 0L) : ((Number) actual).longValue();
                            if (actualVal != expectedVal) {
                                throw new AssertionError(
                                    rec.owner() + "." + rec.name() + tc.args()
                                        + " 不一致: expected=" + expectedVal + " actual=" + actualVal
                                );
                            }
                            checked++;
                        }
                    }
                }
            }
        }
        System.out.println("BRIDGE_OK classes=" + byOwner.size() + " methods=" + records.size() + " verifiedTraces=" + checked);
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
            Number n = (Number) raw.get(i);
            if (paramTypes[i] == int.class) out[i] = n.intValue();
            else if (paramTypes[i] == long.class) out[i] = n.longValue();
            else if (paramTypes[i] == boolean.class) out[i] = n.intValue() != 0;
            else out[i] = raw.get(i);
        }
        return out;
    }
}
