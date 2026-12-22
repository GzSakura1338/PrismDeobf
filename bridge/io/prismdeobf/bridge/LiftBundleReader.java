package io.prismdeobf.bridge;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;

public final class LiftBundleReader {
    public record TraceCase(List<Object> args, Object returnValue, String exception) {}
    public record TryCatch(String start, String end, String handler, String type) {}

    public record LiftRecord(
        String schema,
        String owner,
        String name,
        String desc,
        int access,
        String strategy,
        List<Map<String, Object>> blocks,
        List<TryCatch> tryCatches,
        List<TraceCase> goldenTraces
    ) {}

    private LiftBundleReader() {}

    @SuppressWarnings("unchecked")
    public static List<LiftRecord> readJsonl(Path jsonlPath) throws IOException {
        List<LiftRecord> out = new ArrayList<>();
        for (String line : Files.readAllLines(jsonlPath, StandardCharsets.UTF_8)) {
            if (line.isBlank()) continue;
            Map<String, Object> obj = (Map<String, Object>) MiniJson.parse(line);
            String schema = String.valueOf(obj.get("schema"));
            if (!"prism.lift.v1".equals(schema)) {
                throw new IllegalArgumentException("不支持的 LiftBundle Schema: " + schema);
            }
            List<Map<String, Object>> blocks = (List<Map<String, Object>>) obj.get("blocks");
            List<TryCatch> tries = new ArrayList<>();
            Object rawTries = obj.get("tryCatches");
            if (rawTries instanceof List<?> tlist) {
                for (Object item : tlist) {
                    Map<String, Object> tm = (Map<String, Object>) item;
                    Object tp = tm.get("type");
                    tries.add(new TryCatch(
                        String.valueOf(tm.get("start")),
                        String.valueOf(tm.get("end")),
                        String.valueOf(tm.get("handler")),
                        tp == null ? null : String.valueOf(tp)
                    ));
                }
            }
            List<TraceCase> traces = new ArrayList<>();
            Object rawTraces = obj.get("goldenTraces");
            if (rawTraces instanceof List<?> tl) {
                for (Object item : tl) {
                    Map<String, Object> tm = (Map<String, Object>) item;
                    List<Object> args = (List<Object>) tm.getOrDefault("args", List.of());
                    Object ret = tm.get("returnValue");
                    Object exc = tm.get("exception");
                    traces.add(new TraceCase(args, ret, exc == null ? null : String.valueOf(exc)));
                }
            }
            out.add(new LiftRecord(
                schema,
                String.valueOf(obj.get("owner")),
                String.valueOf(obj.get("name")),
                String.valueOf(obj.get("desc")),
                ((Number) obj.get("access")).intValue(),
                String.valueOf(obj.get("strategy")),
                blocks,
                tries,
                traces
            ));
        }
        return out;
    }
}
