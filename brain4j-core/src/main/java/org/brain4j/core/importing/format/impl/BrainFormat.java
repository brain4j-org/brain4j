package org.brain4j.core.importing.format.impl;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.time.Instant;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;
import java.util.zip.Deflater;
import java.util.zip.ZipEntry;
import java.util.zip.ZipInputStream;
import java.util.zip.ZipOutputStream;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.node.ArrayNode;
import com.fasterxml.jackson.databind.node.ObjectNode;

import org.brain4j.core.importing.SafeTensors;
import org.brain4j.core.importing.format.BinaryFormat;
import org.brain4j.core.importing.io.LayerIO;
import org.brain4j.core.layer.Layer;
import org.brain4j.core.layer.impl.transformer.PositionalEncoding;
import org.brain4j.core.layer.impl.transformer.Transformer;
import org.brain4j.core.model.ModelLayout;
import org.brain4j.core.model.impl.Sequential;
import org.brain4j.math.commons.Commons;
import org.brain4j.math.tensor.Shape;
import org.brain4j.math.tensor.Tensor;
import org.brain4j.math.tensor.impl.CpuTensor;

/**
 * Stores sequential models in a ZIP archive with JSON configuration and SafeTensors weights.
 * Weights are serialized in row-major order while the model retains its CPU storage layout.
 */
public class BrainFormat implements BinaryFormat<Sequential> {

    public static final ObjectMapper MAPPER = new ObjectMapper();
    public static final int FORMAT_VERSION = 1;

    /**
     * {@inheritDoc}
     */
    @Override
    public Sequential deserialize(File file) {
        Map<String, byte[]> files = readZip(file);

        return deserializeModel(files);
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public void serialize(Sequential model, File file) {
        if (model.device() != null) {
            model = model.fork(null);
        }

        Map<String, Tensor> weights = new HashMap<>();

        byte[] config = buildConfig(model, weights);
        byte[] weightData = buildWeights(weights);

        writeZip(file, Map.of(
            "config.json", config,
            "weights.safetensors", weightData
        ));
    }

    private Sequential deserializeModel(Map<String, byte[]> files) {
        try {
            byte[] specsData = files.get("config.json");
            byte[] weightsData = files.get("weights.safetensors");

            Map<String, Tensor> weights = SafeTensors.load(weightsData);
            JsonNode root = MAPPER.readTree(new String(specsData, StandardCharsets.UTF_8));

            int formatVersion = root.get("format_version").asInt();

            if (formatVersion != FORMAT_VERSION) {
                throw Commons.illegalArgument("Invalid format version: " + formatVersion);
            }

            JsonNode architecture = root.get("architecture");
            Map<Integer, Layer> architectureMap = new TreeMap<>();
            Map<Integer, List<String>> layerWeights = new TreeMap<>();
            Map<Integer, JsonNode> layerState = new TreeMap<>();

            for (JsonNode node : architecture) {
                int index = node.get("index").asInt();

                Layer layer = LayerIO.parse(node);
                architectureMap.put(index, layer);
                layerState.put(index, node);

                JsonNode connections = node.get("weights");
                List<String> ids = new ArrayList<>();

                for (JsonNode element : connections) {
                    if (!element.isTextual()) {
                        throw Commons.illegalArgument("All weights must be strings");
                    }

                    ids.add(element.asText());
                }

                layerWeights.put(index, ids);
            }

            JsonNode inputShapeNode = root.get("input_shape");

            if (inputShapeNode == null || !inputShapeNode.isArray() || inputShapeNode.isEmpty()) {
                throw Commons.illegalArgument("Missing or invalid input_shape");
            }

            int[] dims = new int[inputShapeNode.size()];

            for (int i = 0; i < dims.length; i++) {
                dims[i] = inputShapeNode.get(i).asInt();
            }

            Layer[] layers = architectureMap.values().toArray(new Layer[0]);
            Sequential model = ModelLayout.of(Shape.of(dims), layers).compile();
            List<Layer> compiledLayers = model.layers();

            for (int i = 0; i < compiledLayers.size(); i++) {
                Layer layer = compiledLayers.get(i);
                restoreParameters(layer, layerWeights.getOrDefault(i, List.of()), weights);

                JsonNode state = layerState.get(i);

                if (state.path("frozen").asBoolean()) {
                    layer.freeze();
                }

                if (layer instanceof Transformer<?> block) {
                    JsonNode frozen = state.path("frozen_sublayers");
                    block.sublayers().forEach((name, owner) -> {
                        boolean wasFrozen = frozen.path(name).asBoolean(owner.frozen());

                        if (wasFrozen && !owner.frozen()) {
                            owner.freeze();
                        } else if (!wasFrozen && owner.frozen()) {
                            owner.unfreeze();
                        }
                    });
                }
            }

            return model;
        } catch (Exception e) {
            throw new RuntimeException(e);
        }
    }

    private static Map<String, Layer> parameterOwners(Layer layer) {
        if (layer instanceof Transformer<?> block) {
            return block.sublayers();
        }

        return Map.of("", layer);
    }

    private static Map<String, Tensor> checkpointWeights(Layer layer) {
        Map<String, Tensor> result = new LinkedHashMap<>();

        for (var entry : parameterOwners(layer).entrySet()) {
            String prefix = entry.getKey().isEmpty() ? "" : entry.getKey() + ".";
            entry.getValue().parameters().forEach((name, tensor) -> result.put(prefix + name, tensor));
        }

        if (layer instanceof PositionalEncoding positions) {
            result.put("positions", positions.table());
        }

        return result;
    }

    private static void restoreParameters(Layer layer, List<String> ids, Map<String, Tensor> weights) {
        Map<String, Tensor> saved = new HashMap<>();

        for (String id : ids) {
            String[] parts = id.split("\\.", 3);
            Tensor param = weights.get(id);

            if (parts.length != 3 || param == null) {
                throw Commons.illegalArgument("Invalid or missing checkpoint weight '%s'", id);
            }

            saved.put(parts[2], param);
        }

        if (layer instanceof PositionalEncoding positions && saved.containsKey("positions")) {
            positions.loadTable(saved.remove("positions"));
        }

        for (var entry : parameterOwners(layer).entrySet()) {
            String prefix = entry.getKey().isEmpty() ? "" : entry.getKey() + ".";
            Layer owner = entry.getValue();

            for (var target : owner.parameters().entrySet()) {
                String name = prefix + target.getKey();
                Tensor value = saved.remove(name);

                if (value == null || !Arrays.equals(value.shape().dims(), target.getValue().shape().dims())) {
                    throw Commons.illegalArgument("Missing or incompatible weight '%s' in %s", name, LayerIO.type(layer));
                }

                if (target.getValue() instanceof CpuTensor cpu && cpu.transposed() && value instanceof CpuTensor loaded) {
                    value = loaded.packedCopy();
                }

                target.setValue(value.withGrad());
            }
        }

        if (!saved.isEmpty()) {
            throw Commons.illegalArgument("Unexpected weights in %s: %s", LayerIO.type(layer), saved.keySet());
        }
    }

    private byte[] buildConfig(Sequential model, Map<String, Tensor> globalWeights) {
        try {
            ObjectNode root = MAPPER.createObjectNode();
            root.put("format_version", FORMAT_VERSION);
            root.put("created_at", Instant.now().toString());

            ArrayNode inputShape = MAPPER.createArrayNode();

            for (int dim : model.layout().inputShape().dims()) {
                inputShape.add(dim);
            }

            root.set("input_shape", inputShape);

            ArrayNode architecture = MAPPER.createArrayNode();
            List<Layer> layers = model.layers();

            for (int i = 0; i < layers.size(); i++) {
                Layer layer = layers.get(i);
                String type = LayerIO.type(layer);

                ObjectNode container = MAPPER.createObjectNode();
                ArrayNode weights = MAPPER.createArrayNode();

                LayerIO.write(layer, container);

                for (Map.Entry<String, Tensor> entry : checkpointWeights(layer).entrySet()) {
                    String fullName = entry.getKey();
                    String id = "%s.%s.%s".formatted(type, i, fullName);

                    globalWeights.put(id, entry.getValue());
                    weights.add(id);
                }

                container.put("index", i);
                container.put("frozen", layer.frozen());

                if (layer instanceof Transformer<?> block) {
                    ObjectNode frozen = container.putObject("frozen_sublayers");
                    block.sublayers().forEach((name, owner) -> frozen.put(name, owner.frozen()));
                }

                container.set("weights", weights);

                architecture.add(container);
            }

            root.set("architecture", architecture);

            return MAPPER.writeValueAsBytes(root);
        } catch (Exception e) {
            throw new RuntimeException("Failed to build config", e);
        }
    }

    private byte[] buildWeights(Map<String, Tensor> weights) {
        try {
            ObjectNode header = MAPPER.createObjectNode();

            int offset = 0;
            Map<String, byte[]> rawData = new LinkedHashMap<>();

            for (var entry : weights.entrySet()) {
                String name = entry.getKey();
                Tensor tensor = entry.getValue();

                float[] values = tensor instanceof CpuTensor cpu && cpu.transposed()
                    ? cpu.detach().data() : tensor.data();
                int byteSize = values.length * 4;

                ObjectNode info = MAPPER.createObjectNode();

                ArrayNode shape = MAPPER.createArrayNode();

                for (int d : tensor.shape().dims()) {
                    shape.add(d);
                }

                ArrayNode offsets = MAPPER.createArrayNode();
                offsets.add(offset);
                offsets.add(offset + byteSize);

                info.set("shape", shape);
                info.set("data_offsets", offsets);
                info.put("dtype", "F32");

                header.set(name, info);

                ByteBuffer buf = ByteBuffer
                    .allocate(byteSize)
                    .order(ByteOrder.LITTLE_ENDIAN);

                for (float v : values) {
                    buf.putFloat(v);
                }

                rawData.put(name, buf.array());
                offset += byteSize;
            }

            byte[] headerBytes = MAPPER.writeValueAsBytes(header);

            ByteBuffer result = ByteBuffer
                .allocate(8 + headerBytes.length + offset)
                .order(ByteOrder.LITTLE_ENDIAN);

            result.putLong(headerBytes.length);
            result.put(headerBytes);

            for (Map.Entry<String, byte[]> entry : rawData.entrySet()) {
                result.put(entry.getValue());
            }

            return result.array();
        } catch (Exception e) {
            throw new RuntimeException("Failed to build weights", e);
        }
    }

    private Map<String, byte[]> readZip(File file) {
        Map<String, byte[]> result = new HashMap<>();

        try (ZipInputStream zis = new ZipInputStream(new FileInputStream(file))) {
            ZipEntry entry;
            byte[] buffer = new byte[8192];

            while ((entry = zis.getNextEntry()) != null) {
                ByteArrayOutputStream baos = new ByteArrayOutputStream();
                int read;

                while ((read = zis.read(buffer)) != -1) {
                    baos.write(buffer, 0, read);
                }

                result.put(entry.getName(), baos.toByteArray());
            }
        } catch (IOException e) {
            throw new RuntimeException("Failed to read model zip", e);
        }

        return result;
    }

    private void writeZip(File file, Map<String, byte[]> files) {
        try (ZipOutputStream zos = new ZipOutputStream(new FileOutputStream(file))) {
            zos.setLevel(Deflater.BEST_SPEED);

            for (var entry : files.entrySet()) {
                ZipEntry ze = new ZipEntry(entry.getKey());
                zos.putNextEntry(ze);
                zos.write(entry.getValue());
                zos.closeEntry();
            }
        } catch (IOException e) {
            throw new RuntimeException("Failed to write model zip", e);
        }
    }
}
