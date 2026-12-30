package org.brain4j.core.codec.onnx;

import java.util.List;
import java.util.Map;
import java.util.function.BiConsumer;
import java.util.function.Function;

import org.brain4j.core.codec.OnnxCodec;
import org.brain4j.core.importing.onnx.ProtoOnnx.AttributeProto;
import org.brain4j.core.importing.onnx.ProtoOnnx.AttributeProto.AttributeType;
import org.brain4j.core.importing.onnx.ProtoOnnx.NodeProto;
import org.brain4j.math.commons.ScalarFunction;
import org.brain4j.math.convolution.pooling.impl.MaxPooling;
import org.brain4j.math.tensor.autograd.Operation;
import org.brain4j.math.tensor.autograd.impl.ConvolveOperation;
import org.brain4j.math.tensor.autograd.impl.ExtremumOperation;
import org.brain4j.math.tensor.autograd.impl.GatherOperation;
import org.brain4j.math.tensor.autograd.impl.MapOperation;
import org.brain4j.math.tensor.autograd.impl.MaxPoolOperation;
import org.brain4j.math.tensor.autograd.impl.RMSNormOperation;
import org.brain4j.math.tensor.autograd.impl.SignOperation;

/**
 * Supplies codecs for spatial operators, embedding lookup and tensor reductions.
 */
public final class TensorOnnxCodecs {

    private static final Map<ScalarFunction, String> FUNCTIONS = Map.of(
        ScalarFunction.ABS, "Abs",
        ScalarFunction.COS, "Cos",
        ScalarFunction.EXP, "Exp",
        ScalarFunction.LOG, "Log",
        ScalarFunction.NEG, "Neg",
        ScalarFunction.SIN, "Sin",
        ScalarFunction.SQRT, "Sqrt"
    );

    private TensorOnnxCodecs() {}

    /**
     * Resolves a named function without evaluating arbitrary user code.
     *
     * @return the corresponding unary ONNX operator
     * @throws IllegalArgumentException if the mapping or derivative is anonymous
     */
    public static String type(MapOperation operation) {
        if (operation.function() instanceof ScalarFunction named && named.derivative() == operation.derivative()) {
            return FUNCTIONS.get(named);
        }

        throw new IllegalArgumentException("Cannot export an arbitrary Java function to ONNX. "
            + "Use Tensor.map(ScalarFunction) or an equivalent tensor operation such as pow(2).");
    }

    /**
     * Supplies one unary codec per named scalar function.
     *
     * @return codecs for the supported mappings
     */
    public static List<OnnxCodec<MapOperation>> functions() {
        return FUNCTIONS.entrySet().stream().<OnnxCodec<MapOperation>>map(entry -> {
            ScalarFunction fn = entry.getKey();
            return new Codec<>(entry.getValue(), MapOperation.class, (op, node) -> {},
                node -> new MapOperation(fn, fn.derivative()));
        }).toList();
    }

    /**
     * Returns the tensor operators supported by the ONNX registry.
     *
     * @return the codecs indexed by the registry
     */
    public static List<OnnxCodec<?>> codecs() {
        return List.of(
            new Codec<>("Conv", ConvolveOperation.class,
                (op, node) -> strides(node, op.stride()), node -> new ConvolveOperation(stride(node))),
            new Codec<>("MaxPool", MaxPoolOperation.class, TensorOnnxCodecs::encodePool, TensorOnnxCodecs::decodePool),
            new Codec<>("Gather", GatherOperation.class, (op, node) -> {}, node -> {
                require(node, "axis", 0);
                return new GatherOperation();
            }),
            new Codec<>("RMSNormalization", RMSNormOperation.class, (op, node) ->
                node.addAttribute(AttributeProto.newBuilder().setName("epsilon")
                    .setType(AttributeType.FLOAT).setF((float) op.epsilon())), node -> {
                require(node, "stash_type", 1);
                return new RMSNormOperation(decimal(node, "epsilon", 1e-5f));
            }),
            new Codec<>("Sign", SignOperation.class, (op, node) -> {}, node -> new SignOperation()),
            extremum("ReduceMin", false),
            extremum("ReduceMax", true)
        );
    }

    private static Codec<ExtremumOperation> extremum(String type, boolean maximum) {
        return new Codec<>(type, ExtremumOperation.class, (op, node) -> integer(node, "keepdims", 0), node -> {
            if (integer(node, "keepdims", 1) != 0 || attribute(node, "axes") != null || node.getInputCount() > 1) {
                throw new IllegalArgumentException(type + " requires a global reduction with keepdims=0");
            }

            return new ExtremumOperation(maximum);
        });
    }

    private static void encodePool(MaxPoolOperation operation, NodeProto.Builder node) {
        MaxPooling pool = operation.pooling();
        strides(node, pool.stride());
        node.addAttribute(AttributeProto.newBuilder().setName("kernel_shape")
            .setType(AttributeType.INTS).addInts(pool.windowHeight()).addInts(pool.windowWidth()));
    }

    private static MaxPoolOperation decodePool(NodeProto node) {
        AttributeProto kernel = attribute(node, "kernel_shape");

        if (kernel == null || kernel.getIntsCount() != 2
            || kernel.getInts(0) <= 0 || kernel.getInts(1) <= 0 || node.getOutputCount() > 1) {
            throw new IllegalArgumentException("Expected 2D MaxPool without an indices output");
        }

        return new MaxPoolOperation(stride(node), Math.toIntExact(kernel.getInts(0)), Math.toIntExact(kernel.getInts(1)));
    }

    private static void strides(NodeProto.Builder node, int stride) {
        node.addAttribute(AttributeProto.newBuilder().setName("strides")
            .setType(AttributeType.INTS).addInts(stride).addInts(stride));
    }

    private static int stride(NodeProto node) {
        require(node, "group", 1);
        require(node, "ceil_mode", 0);

        for (AttributeProto attr : node.getAttributeList()) {
            boolean unsupported = switch (attr.getName()) {
                case "pads" -> attr.getIntsList().stream().anyMatch(value -> value != 0);
                case "dilations" -> attr.getIntsList().stream().anyMatch(value -> value != 1);
                case "auto_pad" -> !List.of("VALID", "NOTSET").contains(attr.getS().toStringUtf8());
                default -> false;
            };

            if (unsupported) {
                throw new IllegalArgumentException("Unsupported " + node.getOpType() + " attribute " + attr.getName());
            }
        }

        AttributeProto strides = attribute(node, "strides");

        if (strides == null) {
            return 1;
        }

        if (strides.getIntsCount() != 2 || strides.getInts(0) != strides.getInts(1) || strides.getInts(0) <= 0) {
            throw new IllegalArgumentException("Expected equal positive spatial strides");
        }

        return Math.toIntExact(strides.getInts(0));
    }

    static AttributeProto attribute(NodeProto node, String name) {
        for (AttributeProto attr : node.getAttributeList()) {
            if (attr.getName().equals(name)) {
                return attr;
            }
        }

        return null;
    }

    static void integer(NodeProto.Builder node, String name, int value) {
        node.addAttribute(AttributeProto.newBuilder().setName(name).setType(AttributeType.INT).setI(value));
    }

    static int integer(NodeProto node, String name, int fallback) {
        AttributeProto attr = attribute(node, name);
        return attr == null ? fallback : Math.toIntExact(attr.getI());
    }

    static float decimal(NodeProto node, String name, float fallback) {
        AttributeProto attr = attribute(node, name);
        return attr == null ? fallback : attr.getF();
    }

    private static void require(NodeProto node, String name, int expected) {
        if (integer(node, name, expected) != expected) {
            throw new IllegalArgumentException(node.getOpType() + " requires " + name + "=" + expected);
        }
    }

    /**
     * Pairs a typed attribute writer with its inverse.
     */
    private record Codec<T extends Operation>(String type, Class<T> targetClass,
                                               BiConsumer<T, NodeProto.Builder> write,
                                               Function<NodeProto, T> read) implements OnnxCodec<T> {

        /**
         * {@inheritDoc}
         */
        @Override
        public void encode(T operation, NodeProto.Builder builder) {
            write.accept(operation, builder);
        }

        /**
         * {@inheritDoc}
         */
        @Override
        public T decode(NodeProto node) {
            return read.apply(node);
        }
    }
}
