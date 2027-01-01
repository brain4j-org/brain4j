package org.brain4j.core.importing.format.impl;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.Comparator;
import java.util.Deque;
import java.util.HashMap;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.random.RandomGenerator;

import org.brain4j.core.Brain4J;
import org.brain4j.core.codec.onnx.OnnxGraphDecoder;
import org.brain4j.core.codec.onnx.OnnxGraphDecoder.Step;
import org.brain4j.core.codec.onnx.OnnxGraphEncoder;
import org.brain4j.core.importing.format.BinaryFormat;
import org.brain4j.core.importing.io.OnnxIO;
import org.brain4j.core.importing.onnx.ProtoOnnx.AttributeProto;
import org.brain4j.core.importing.onnx.ProtoOnnx.GraphProto;
import org.brain4j.core.importing.onnx.ProtoOnnx.ModelProto;
import org.brain4j.core.importing.onnx.ProtoOnnx.NodeProto;
import org.brain4j.core.importing.onnx.ProtoOnnx.OperatorSetIdProto;
import org.brain4j.core.importing.onnx.ProtoOnnx.TensorProto;
import org.brain4j.core.importing.onnx.ProtoOnnx.TensorProto.DataType;
import org.brain4j.core.importing.onnx.ProtoOnnx.TensorShapeProto;
import org.brain4j.core.importing.onnx.ProtoOnnx.TypeProto;
import org.brain4j.core.importing.onnx.ProtoOnnx.ValueInfoProto;
import org.brain4j.core.layer.Layer;
import org.brain4j.core.layer.Node;
import org.brain4j.core.model.impl.Graph;
import org.brain4j.math.Tensors;
import org.brain4j.math.commons.Commons;
import org.brain4j.math.data.StatesCache;
import org.brain4j.math.gpu.device.Device;
import org.brain4j.math.tensor.Shape;
import org.brain4j.math.tensor.Tensor;
import org.brain4j.math.tensor.autograd.AutogradContext;
import org.brain4j.math.tensor.autograd.Operation;
import org.brain4j.math.tensor.impl.CpuTensor;
import org.brain4j.math.tensor.impl.GpuTensor;

/**
 * Imports and exports graph models in ONNX format.
 * Use it to exchange models with external frameworks.
 */
public class OnnxFormat implements BinaryFormat<Graph> {

    /**
     * {@inheritDoc}
     */
    @Override
    public Graph deserialize(File file) {
        try {
            byte[] data = Files.readAllBytes(file.toPath());
            ModelProto modelProto = ModelProto.parseFrom(data);
            GraphProto graphProto = modelProto.getGraph();

            Map<String, TensorProto> initializers = new HashMap<>();
            Map<String, Tensor> tensors = new HashMap<>();
            Map<String, Node> tensorToNode = new HashMap<>();
            Map<Node, Integer> inputOrder = new IdentityHashMap<>();
            Map<String, Shape> runtimeShapes = new HashMap<>();

            for (TensorProto tensor : graphProto.getInitializerList()) {
                initializers.put(tensor.getName(), tensor);
            }

            for (ValueInfoProto inputInfo : graphProto.getInputList()) {
                String name = inputInfo.getName();

                if (initializers.containsKey(name)) {
                    continue;
                }

                TypeProto.Tensor tensorType = inputInfo.getType().getTensorType();
                TensorShapeProto shapeProto = tensorType.getShape();

                int[] dims = shapeProto.getDimList().stream()
                    .mapToInt(d -> (int) d.getDimValue())
                    .toArray();

                Shape shape = Shape.of(dims);
                runtimeShapes.put(name, shape);
                Node inputNode = Node.input(new OnnxInputShape(layerShape(shape), dims));
                inputOrder.put(inputNode, inputOrder.size());
                tensorToNode.put(name, inputNode);
            }

            List<NodeProto> pending = new ArrayList<>();

            for (NodeProto node : graphProto.getNodeList()) {
                if (node.getOpType().equals("Constant")) {
                    AttributeProto value = node.getAttributeList().stream()
                        .filter(attribute -> attribute.getName().equals("value") && attribute.hasT())
                        .findFirst()
                        .orElseThrow(() -> new IllegalArgumentException("Expected a tensor-valued ONNX Constant"));
                    initializers.put(node.getOutput(0), value.getT());
                } else {
                    pending.add(node);
                }
            }

            initializers.forEach((name, tensor) -> runtimeShapes.put(name,
                Shape.of(tensor.getDimsList().stream().mapToInt(Math::toIntExact).toArray())));
            OnnxGraphDecoder decoder = new OnnxGraphDecoder(graphProto, initializers);

            while (!pending.isEmpty()) {
                List<NodeProto> deferred = new ArrayList<>();
                boolean progressed = false;

                for (NodeProto nodeProto : pending) {
                    boolean ready = nodeProto.getInputList().stream()
                        .allMatch(name -> name.isEmpty() || initializers.containsKey(name) || tensorToNode.containsKey(name));

                    if (!ready) {
                        deferred.add(nodeProto);
                        continue;
                    }

                    progressed = true;

                    for (Step step : decoder.decode(nodeProto, runtimeShapes)) {
                        Operation op = step.operation();
                        List<String> inputNames = step.inputs();

                        if (inputNames.size() != op.requiredInputs()) {
                            throw Commons.illegalArgument("Unsupported input count for %s: %d",
                                nodeProto.getOpType(), inputNames.size());
                        }

                        Map<String, Tensor> nodeConstants = new HashMap<>();
                        List<Node> nodeInputs = new ArrayList<>();

                        for (String name : inputNames) {
                            TensorProto initializer = initializers.get(name);

                            if (initializer != null) {
                                Tensor value = tensors.computeIfAbsent(name, _ -> deserializeTensor(initializer));
                                nodeConstants.put(name, value);
                            } else {
                                nodeInputs.add(tensorToNode.get(name));
                            }
                        }

                        String output = step.output();

                        if (nodeInputs.isEmpty()) {
                            Tensor[] values = inputNames.stream().map(nodeConstants::get).toArray(Tensor[]::new);
                            Tensor result = op.compute(values);
                            initializers.put(output, serializeTensor(output, result));
                            tensors.put(output, result);
                            runtimeShapes.put(output, result.shape());
                            continue;
                        }

                        Shape resultShape = inferRuntimeShape(op, inputNames, nodeConstants, runtimeShapes);
                        Layer layer = new OnnxOperationLayer(op, inputNames, nodeConstants, layerShape(resultShape));
                        tensorToNode.put(output, layer.apply(nodeInputs.toArray(Node[]::new)));
                        runtimeShapes.put(output, resultShape);
                    }
                }

                if (!progressed && !deferred.isEmpty()) {
                    throw Commons.illegalState("Unresolvable node cycle for %d nodes (e.g. '%s')",
                        deferred.size(), deferred.getFirst().getName());
                }

                pending = deferred;
            }

            List<Node> outputNodes = new ArrayList<>();

            for (ValueInfoProto outInfo : graphProto.getOutputList()) {
                String outName = outInfo.getName();
                Node outNode = tensorToNode.get(outName);

                if (outNode == null) {
                    throw Commons.illegalState("Output tensor '%s' has no producer", outName);
                }

                outputNodes.add(outNode);
            }

            if (outputNodes.isEmpty()) {
                throw Commons.illegalState("ONNX graph has no outputs");
            }

            Graph graph = Graph.of(outputNodes.toArray(Node[]::new));
            graph.input().sort(Comparator.comparingInt(inputOrder::get));
            return graph;
        } catch (Exception e) {
            throw new RuntimeException("Failed to deserialize ONNX model", e);
        }
    }

    private static Shape inferRuntimeShape(Operation op, List<String> names, Map<String, Tensor> constants,
                                           Map<String, Shape> shapes) {
        // A reduction can remove the batch axis, so retain the exact ONNX ranks between nodes.
        Tensor[] inputs = new Tensor[names.size()];

        for (int i = 0; i < names.size(); i++) {
            String name = names.get(i);
            Tensor constant = constants.get(name);
            inputs[i] = constant != null ? constant : Tensors.zeros(shapes.get(name));
        }

        return op.compute(inputs).shape();
    }

    private static Shape layerShape(Shape shape) {
        int[] dims = shape.dims();

        if (dims.length > 1 && dims[0] == 1) {
            return Shape.of(Arrays.copyOfRange(dims, 1, dims.length));
        }

        return shape;
    }

    /**
     * Keeps the ONNX input dimensions when an imported graph is exported again.
     *
     * @param layerShape dimensions used by Brain4J layers
     * @param original dimensions declared by ONNX
     */
    private static final class OnnxInputShape extends Shape {

        private final Shape original;

        private OnnxInputShape(Shape layerShape, int[] original) {
            super(layerShape.dims());
            this.original = Shape.of(original);
        }

        private Shape original() {
            return original;
        }
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public void serialize(Graph model, File file) {
        if (model.device() != null) {
            model = model.fork(null);
        }

        GraphProto.Builder graphBuilder = GraphProto.newBuilder();

        Map<Tensor, String> weightsMap = Collections.synchronizedMap(new IdentityHashMap<>());
        Map<Tensor, String> tensorNames = Collections.synchronizedMap(new IdentityHashMap<>());
        AtomicInteger counter = new AtomicInteger(0);

        addInitializers(model, graphBuilder, weightsMap);

        List<Node> inputNodes = model.input();

        if (inputNodes.isEmpty()) {
            throw Commons.illegalState("Graph has no input nodes, cannot export to ONNX");
        }

        List<Tensor> dummyInputsWithGrad = new ArrayList<>();

        for (Node inputNode : inputNodes) {
            List<Shape> inputShapes = inputNode.outputShapes();

            if (inputShapes == null || inputShapes.isEmpty()) {
                throw Commons.illegalState("Input node has no output shapes, cannot export to ONNX");
            }

            Shape shape = inputShapes.getFirst();

            if (Arrays.stream(shape.dims()).anyMatch(dim -> dim < 0)) {
                throw new IllegalArgumentException("ONNX tracing requires concrete input dimensions, got " + shape);
            }

            Tensor dummy = shape instanceof OnnxInputShape imported
                ? Tensors.zeros(imported.original()) : Tensors.zeros(shape).unsqueeze();
            dummyInputsWithGrad.add(dummy.withGrad());
        }

        // Gradient-enabled inputs record operations while inference mode keeps dropout disabled.
        Tensor[] outputs = model.predict(new StatesCache(), dummyInputsWithGrad.toArray(Tensor[]::new));

        for (Tensor in : dummyInputsWithGrad) {
            extractInput(in, graphBuilder, counter, tensorNames, weightsMap);
        }

        for (Tensor out : outputs) {
            extractOutput(out, graphBuilder, counter, tensorNames, weightsMap);
        }

        Set<Tensor> graphInputs = Collections.newSetFromMap(new IdentityHashMap<>());
        graphInputs.addAll(dummyInputsWithGrad);

        buildNodesFromTensors(outputs, counter, tensorNames, weightsMap, graphBuilder, graphInputs);

        graphBuilder.setName(file.getName());
        int version = OnnxGraphEncoder.opset(graphBuilder);
        OperatorSetIdProto opset = OperatorSetIdProto.newBuilder()
            .setDomain("")
            .setVersion(version)
            .build();

        // Tensor metadata was introduced in IR 10. Keep older runtimes usable when possible.
        boolean hasTensorMetadata = graphBuilder.getInitializerList().stream()
            .anyMatch(tensor -> tensor.getMetadataPropsCount() > 0);

        ModelProto modelProto = ModelProto.newBuilder()
            .setIrVersion(version >= 23 ? 11 : hasTensorMetadata ? 10 : 9)
            .setProducerName("Brain4J")
            .setProducerVersion(Brain4J.version())
            .setGraph(graphBuilder)
            .addOpsetImport(opset)
            .build();

        try (FileOutputStream out = new FileOutputStream(file)) {
            out.write(modelProto.toByteArray());
        } catch (IOException e) {
            throw new RuntimeException(e);
        }
    }

    private void addInitializers(Graph model, GraphProto.Builder graphBuilder, Map<Tensor, String> weightsMap) {
        List<Layer> layers = model.layers();

        for (int i = 0; i < layers.size(); i++) {
            Layer layer = layers.get(i);

            for (Map.Entry<String, Tensor> entry : layer.parameters().entrySet()) {
                String paramName = entry.getKey();
                Tensor tensor = entry.getValue();
                String name = "layer_" + i + "_" + paramName;

                if (!weightsMap.containsKey(tensor)) {
                    weightsMap.put(tensor, name);
                    graphBuilder.addInitializer(serializeTensor(name, tensor));
                }
            }
        }
    }

    private void buildNodesFromTensors(Tensor[] outputs, AtomicInteger counter,
                                        Map<Tensor, String> tensorNames, Map<Tensor, String> weightsMap,
                                        GraphProto.Builder graphBuilder, Set<Tensor> graphInputs) {
        Deque<Tensor> stack = new ArrayDeque<>(Arrays.asList(outputs));
        Set<Tensor> visited = Collections.newSetFromMap(new IdentityHashMap<>());

        // Postorder keeps shared producers before every consumer, even across unequal paths.
        while (!stack.isEmpty()) {
            Tensor tensor = stack.peek();
            AutogradContext ctx = tensor.autogradContext();

            if (visited.contains(tensor)) {
                stack.pop();
                continue;
            }

            if (ctx == null || ctx.operation() == null) {
                stack.pop();
                visited.add(tensor);

                if (!graphInputs.contains(tensor) && !weightsMap.containsKey(tensor)) {
                    String name = generateName(counter, tensor, tensorNames, weightsMap);
                    weightsMap.put(tensor, name);
                    graphBuilder.addInitializer(serializeTensor(name, tensor));
                }

                continue;
            }

            for (Tensor input : ctx.inputs()) {
                if (!visited.contains(input)) {
                    stack.push(input);
                }
            }

            if (stack.peek() != tensor) {
                continue;
            }

            stack.pop();
            visited.add(tensor);
            Operation op = ctx.operation();
            String opType = OnnxIO.encodeType(op);

            if (opType == null) {
                throw Commons.illegalState("No ONNX mapping for operation %s", op.getClass().getName());
            }

            NodeProto.Builder nodeBuilder = NodeProto.newBuilder()
                .setName(opType + "_" + graphBuilder.getNodeCount())
                .setOpType(opType);

            for (Tensor input : ctx.inputs()) {
                nodeBuilder.addInput(generateName(counter, input, tensorNames, weightsMap));
            }

            nodeBuilder.addOutput(generateName(counter, tensor, tensorNames, weightsMap));
            OnnxGraphEncoder.append(op, ctx.inputs()[0].shape(), nodeBuilder, graphBuilder);
        }
    }

    private String generateName(AtomicInteger counter, Tensor tensor,
                                Map<Tensor, String> tensorNames, Map<Tensor, String> weightsMap) {
        String w = weightsMap.get(tensor);

        return w != null ? w : tensorNames.computeIfAbsent(tensor, _ -> "tensor_" + counter.getAndIncrement());
    }

    private void extractInput(Tensor input, GraphProto.Builder graphBuilder, AtomicInteger counter,
                              Map<Tensor, String> tensorNames, Map<Tensor, String> weightsMap) {
        ValueInfoProto.Builder proto = ValueInfoProto.newBuilder();
        extractTensor(input, counter, tensorNames, weightsMap, proto, input.shape().dims());
        graphBuilder.addInput(proto);
    }

    private void extractOutput(Tensor output, GraphProto.Builder graphBuilder, AtomicInteger counter,
                               Map<Tensor, String> tensorNames, Map<Tensor, String> weightsMap) {
        ValueInfoProto.Builder proto = ValueInfoProto.newBuilder();
        extractTensor(output, counter, tensorNames, weightsMap, proto, output.shape().dims());
        graphBuilder.addOutput(proto);
    }

    private void extractTensor(Tensor tensor, AtomicInteger counter, Map<Tensor, String> tensorNames,
                               Map<Tensor, String> weightsMap, ValueInfoProto.Builder proto, int[] shape) {
        TypeProto.Tensor.Builder tensorProto = TypeProto.Tensor.newBuilder();
        TensorShapeProto.Builder shapeProto = TensorShapeProto.newBuilder();

        for (int dim : shape) {
            shapeProto.addDim(TensorShapeProto.Dimension.newBuilder().setDimValue(dim));
        }

        tensorProto.setElemType(TensorProto.DataType.FLOAT.getNumber()).setShape(shapeProto);
        proto.setName(generateName(counter, tensor, tensorNames, weightsMap))
            .setType(TypeProto.newBuilder().setTensorType(tensorProto));
    }

    private TensorProto serializeTensor(String name, Tensor tensor) {
        TensorProto.Builder builder = TensorProto.newBuilder()
            .setName(name)
            .setDataType(TensorProto.DataType.FLOAT.getNumber());

        for (long dim : tensor.shape().dims()) {
            builder.addDims(dim);
        }

        float[] values = tensor instanceof CpuTensor cpu && cpu.transposed() ? cpu.detach().data() : tensor.data();

        for (float val : values) {
            builder.addFloatData(val);
        }

        return builder.build();
    }

    private Tensor deserializeTensor(TensorProto tensor) {
        int[] shape = tensor.getDimsList().stream().mapToInt(Math::toIntExact).toArray();
        ByteBuffer raw = tensor.getRawData().asReadOnlyByteBuffer().order(ByteOrder.LITTLE_ENDIAN);
        float[] data = new float[Tensors.computeSize(shape)];
        boolean binary = raw.hasRemaining();

        for (int i = 0; i < data.length; i++) {
            data[i] = switch (tensor.getDataType()) {
                case DataType.FLOAT_VALUE -> binary ? raw.getFloat() : tensor.getFloatData(i);
                case DataType.DOUBLE_VALUE -> (float) (binary ? raw.getDouble() : tensor.getDoubleData(i));
                case DataType.INT32_VALUE -> binary ? raw.getInt() : tensor.getInt32Data(i);
                case DataType.INT64_VALUE -> binary ? raw.getLong() : tensor.getInt64Data(i);
                default -> throw new IllegalArgumentException("Unsupported ONNX tensor type " + tensor.getDataType());
            };
        }

        return Tensors.create(shape, data);
    }

    /**
     * Wraps a single ONNX operation as a graph layer.
     * Use it to import ONNX nodes that have no direct layer mapping.
     *
     * <p>Accepts one tensor for each input that is supplied by the graph.
     * Input shapes follow the wrapped operation's requirements.
     */
    public static class OnnxOperationLayer extends Layer {

        private final Operation op;
        private final List<String> inputNames;
        private final Map<String, Tensor> constants;
        private final Shape importedOutputShape;

        /**
         * Create a layer for the given operation and wiring.
         */
        public OnnxOperationLayer(Operation op, List<String> inputNames, Map<String, Tensor> constants) {
            this(op, inputNames, constants, null);
        }

        private OnnxOperationLayer(Operation op, List<String> inputNames, Map<String, Tensor> constants, Shape outputShape) {
            this.importedOutputShape = outputShape;
            this.op = op;
            this.inputNames = List.copyOf(inputNames);
            this.constants = new HashMap<>(constants);
        }

        /**
         * Return the wrapped operation.
         *
         * @return the operation
         */
        public Operation operation() {
            return op;
        }

        /**
         * Return the ONNX input names in order.
         *
         * @return the input names
         */
        public List<String> inputNames() {
            return inputNames;
        }

        /**
         * Return constant tensors keyed by input name.
         *
         * @return the constants
         */
        public Map<String, Tensor> constants() {
            return constants;
        }

        /**
         * {@inheritDoc}
         */
        @Override
        public void build(List<Shape> inputShapes) {
        }

        /**
         * {@inheritDoc}
         */
        @Override
        public void initWeights(List<Shape> inputShapes, RandomGenerator rng) {
        }

        /**
         * {@inheritDoc}
         */
        @Override
        public List<Shape> inferOutputShapes(List<Shape> inputShapes) {
            if (importedOutputShape != null) {
                return List.of(importedOutputShape);
            }

            Tensor[] inputs = inputShapes.stream()
                .map(shape -> Tensors.zeros(shape).unsqueeze())
                .toArray(Tensor[]::new);
            Tensor output = forward(new StatesCache(), inputs)[0];
            return List.of(layerShape(output.shape()));
        }

        /**
         * {@inheritDoc}
         */
        @Override
        public Tensor[] forward(StatesCache cache, Tensor... inputs) {
            Tensor[] full = new Tensor[inputNames.size()];
            int idx = 0;

            for (int i = 0; i < inputNames.size(); i++) {
                String name = inputNames.get(i);
                Tensor c = constants.get(name);

                if (c != null) {
                    full[i] = c;
                } else {
                    if (idx >= inputs.length) {
                        throw Commons.illegalState("Missing input for ONNX op %s at position %d (name=%s)",
                            op.getClass().getSimpleName(), i, name);
                    }

                    full[i] = inputs[idx++];
                }
            }

            if (full.length == op.requiredInputs() && Arrays.stream(full).anyMatch(Tensor::usesGrad)) {
                return tensors(full[0].forward(op, Arrays.copyOfRange(full, 1, full.length)));
            }

            return tensors(op.compute(full));
        }

        /**
         * {@inheritDoc}
         */
        @Override
        public Layer to(Device device) {
            constants.replaceAll((name, tensor) -> device == null ? tensor.to(null) : GpuTensor.persistent(tensor, device));
            return this;
        }

        /**
         * {@inheritDoc}
         */
        @Override
        public Layer copy() {
            return new OnnxOperationLayer(op, inputNames, constants, importedOutputShape);
        }
    }
}
