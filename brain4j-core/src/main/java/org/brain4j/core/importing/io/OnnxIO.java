package org.brain4j.core.importing.io;

import java.util.ArrayList;
import java.util.EnumMap;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

import org.brain4j.core.codec.OnnxCodec;
import org.brain4j.core.codec.onnx.AddOnnxCodec;
import org.brain4j.core.codec.onnx.ConcatOnnxCodec;
import org.brain4j.core.codec.onnx.ConstantInputCodec;
import org.brain4j.core.codec.onnx.DivOnnxCodec;
import org.brain4j.core.codec.onnx.EluOnnxCodec;
import org.brain4j.core.codec.onnx.ExpandOnnxCodec;
import org.brain4j.core.codec.onnx.GeluOnnxCodec;
import org.brain4j.core.codec.onnx.GemmOnnxCodec;
import org.brain4j.core.codec.onnx.LayerNormOnnxCodec;
import org.brain4j.core.codec.onnx.LeakyReluOnnxCodec;
import org.brain4j.core.codec.onnx.LinearOnnxCodec;
import org.brain4j.core.codec.onnx.MatMulOnnxCodec;
import org.brain4j.core.codec.onnx.MishOnnxCodec;
import org.brain4j.core.codec.onnx.MulOnnxCodec;
import org.brain4j.core.codec.onnx.PowOnnxCodec;
import org.brain4j.core.codec.onnx.ReduceSumOnnxCodec;
import org.brain4j.core.codec.onnx.ReluOnnxCodec;
import org.brain4j.core.codec.onnx.ReshapeOnnxCodec;
import org.brain4j.core.codec.onnx.ScalarArithmeticOnnxCodec;
import org.brain4j.core.codec.onnx.SigmoidOnnxCodec;
import org.brain4j.core.codec.onnx.SliceOnnxCodec;
import org.brain4j.core.codec.onnx.SoftPlusOnnxCodec;
import org.brain4j.core.codec.onnx.SoftmaxOnnxCodec;
import org.brain4j.core.codec.onnx.SqueezeOnnxCodec;
import org.brain4j.core.codec.onnx.SubOnnxCodec;
import org.brain4j.core.codec.onnx.SwishOnnxCodec;
import org.brain4j.core.codec.onnx.TanhOnnxCodec;
import org.brain4j.core.codec.onnx.TensorOnnxCodecs;
import org.brain4j.core.codec.onnx.TransposeOnnxCodec;
import org.brain4j.core.importing.onnx.ProtoOnnx.GraphProto;
import org.brain4j.core.importing.onnx.ProtoOnnx.NodeProto;
import org.brain4j.core.importing.onnx.ProtoOnnx.TensorProto;
import org.brain4j.math.activation.Activation;
import org.brain4j.math.activation.impl.ELU;
import org.brain4j.math.activation.impl.GELU;
import org.brain4j.math.activation.impl.LeakyReLU;
import org.brain4j.math.activation.impl.Linear;
import org.brain4j.math.activation.impl.Mish;
import org.brain4j.math.activation.impl.ReLU;
import org.brain4j.math.activation.impl.Sigmoid;
import org.brain4j.math.activation.impl.SoftPlus;
import org.brain4j.math.activation.impl.Softmax;
import org.brain4j.math.activation.impl.Swish;
import org.brain4j.math.activation.impl.Tanh;
import org.brain4j.math.commons.Commons;
import org.brain4j.math.tensor.autograd.Operation;
import org.brain4j.math.tensor.autograd.impl.ActivationOperation;
import org.brain4j.math.tensor.autograd.impl.ExtremumOperation;
import org.brain4j.math.tensor.autograd.impl.FlipOperation;
import org.brain4j.math.tensor.autograd.impl.MapOperation;
import org.brain4j.math.tensor.autograd.impl.ScalarArithmeticOperation;
import org.brain4j.math.tensor.autograd.impl.ScalarArithmeticOperation.Kind;
import org.brain4j.math.tensor.autograd.impl.SoftmaxOperation;
import org.brain4j.math.tensor.autograd.impl.TensorPowOperation;

/**
 * Maps ONNX op types to codecs for import and export.
 * Use it to decode nodes and encode operations.
 */
public final class OnnxIO {

    private static final Map<String, OnnxCodec<? extends Operation>> BY_TYPE = new HashMap<>();
    private static final List<OnnxCodec<? extends Operation>> ALL = new ArrayList<>();

    private static final Map<Kind, ScalarArithmeticOnnxCodec> SCALARS = new EnumMap<>(Kind.class);
    private static final Map<String, ScalarArithmeticOnnxCodec> SCALAR_BY_TYPE = new HashMap<>();

    private static final Map<Class<? extends Activation>, String> ACTIVATION_TO_ONNX = Map.ofEntries(
        Map.entry(ReLU.class, "Relu"),
        Map.entry(GELU.class, "Gelu"),
        Map.entry(Softmax.class, "Softmax"),
        Map.entry(Sigmoid.class, "Sigmoid"),
        Map.entry(Tanh.class, "Tanh"),
        Map.entry(LeakyReLU.class, "LeakyRelu"),
        Map.entry(ELU.class, "Elu"),
        Map.entry(SoftPlus.class, "Softplus"),
        Map.entry(Mish.class, "Mish"),
        Map.entry(Swish.class, "SiLU"),
        Map.entry(Linear.class, "Identity")
    );

    static {
        TensorOnnxCodecs.codecs().forEach(OnnxIO::register);
        TensorOnnxCodecs.functions().forEach(OnnxIO::register);
        register(new AddOnnxCodec());
        register(new SubOnnxCodec());
        register(new MulOnnxCodec());
        register(new DivOnnxCodec());
        register(new PowOnnxCodec());
        register(new ReduceSumOnnxCodec());
        register(new ExpandOnnxCodec());
        register(new MatMulOnnxCodec());
        register(new GemmOnnxCodec());
        register(new ConcatOnnxCodec());
        register(new SqueezeOnnxCodec());
        register(new LayerNormOnnxCodec());
        register(new ReshapeOnnxCodec());
        register(new TransposeOnnxCodec());
        register(new SliceOnnxCodec());
        register(new ReluOnnxCodec());
        register(new SigmoidOnnxCodec());
        register(new TanhOnnxCodec());
        register(new LeakyReluOnnxCodec());
        register(new GeluOnnxCodec());
        register(new SoftmaxOnnxCodec());
        register(new EluOnnxCodec());
        register(new SoftPlusOnnxCodec());
        register(new MishOnnxCodec());
        register(new SwishOnnxCodec());
        register(new LinearOnnxCodec());

        for (Kind kind : Kind.values()) {
            ScalarArithmeticOnnxCodec codec = new ScalarArithmeticOnnxCodec(kind);
            SCALARS.put(kind, codec);
            SCALAR_BY_TYPE.put(codec.type(), codec);
        }
    }

    private OnnxIO() {
    }

    private static void register(OnnxCodec<? extends Operation> codec) {
        if (BY_TYPE.put(codec.type(), codec) != null) {
            throw Commons.illegalState("Duplicate ONNX codec type: %s", codec.type());
        }

        ALL.add(codec);
    }

    /**
     * Find the codec for the given ONNX op type.
     *
     * @return the codec, or {@code null} if missing
     */
    public static OnnxCodec<? extends Operation> get(String type) {
        return BY_TYPE.get(type);
    }

    /**
     * Decode a node into its operation.
     *
     * @param node the source node
     * @return the operation, or {@code null} if unknown
     */
    public static Operation decode(NodeProto node) {
        return decode(node, Map.of());
    }

    /**
     * Resolves constant parameters while preserving ordinary binary tensor operations.
     *
     * @param node source node
     * @param initializers tensors indexed by ONNX input name
     * @return the decoded operation, or {@code null} for an unknown type
     */
    public static Operation decode(NodeProto node, Map<String, TensorProto> initializers) {
        String type = node.getOpType();
        OnnxCodec<?> codec = BY_TYPE.get(type);

        if (node.getInputCount() == 2) {
            TensorProto parameter = initializers.get(node.getInput(1));

            if (type.equals("Pow") && (parameter == null || parameter.getDimsCount() != 0)) {
                return new TensorPowOperation();
            }

            if (codec instanceof ConstantInputCodec<?> constant) {
                if (parameter == null) {
                    throw new IllegalArgumentException(type + " requires a constant second input");
                }

                return constant.decode(node, parameter);
            }

            ScalarArithmeticOnnxCodec scalar = SCALAR_BY_TYPE.get(type);

            if (scalar != null && parameter != null && parameter.getDimsCount() == 0) {
                return scalar.decode(node, parameter);
            }
        }

        return codec == null ? null : codec.decode(node);
    }

    /**
     * Finds the ONNX type of a Brain4J operation.
     *
     * @param op operation to export
     * @return the type, or {@code null} if unsupported
     */
    public static String encodeType(Operation op) {
        return switch (op) {
            case TensorPowOperation ignored -> "Pow";
            case SoftmaxOperation ignored -> "Softmax";
            case FlipOperation ignored -> "Slice";
            default -> {
                OnnxCodec<?> codec = findCodecForOp(op);
                yield codec == null ? null : codec.type();
            }
        };
    }

    /**
     * Encodes a standalone node with no graph-owned parameters.
     *
     * @param op operation to export
     * @param builder target node
     */
    public static void encode(Operation op, NodeProto.Builder builder) {
        encode(op, builder, null);
    }

    /**
     * Encodes attributes and appends any constant input after the data inputs.
     *
     * @param op operation to export
     * @param builder target node with its data inputs
     * @param graph destination for constant inputs
     */
    public static void encode(Operation op, NodeProto.Builder builder, GraphProto.Builder graph) {
        OnnxCodec<?> codec = findCodecForOp(op);

        if (codec != null) {
            encode(codec, op, builder, graph);
        }
    }

    private static <T extends Operation> void encode(OnnxCodec<T> codec, Operation op,
                                                     NodeProto.Builder builder, GraphProto.Builder graph) {
        T operation = codec.targetClass().cast(op);

        if (graph != null && codec instanceof ConstantInputCodec<T> constant) {
            constant.encode(operation, builder, graph);
        } else {
            codec.encode(operation, builder);
        }
    }

    private static OnnxCodec<?> findCodecForOp(Operation op) {
        if (op instanceof MapOperation map) {
            return BY_TYPE.get(TensorOnnxCodecs.type(map));
        }

        if (op instanceof ExtremumOperation extremum) {
            return BY_TYPE.get(extremum.maximum() ? "ReduceMax" : "ReduceMin");
        }

        if (op instanceof ScalarArithmeticOperation scalar) {
            return SCALARS.get(scalar.kind());
        }

        if (op instanceof ActivationOperation(Activation activation)) {
            return BY_TYPE.get(ACTIVATION_TO_ONNX.get(activation.getClass()));
        }

        for (OnnxCodec<?> codec : ALL) {
            if (codec.targetClass().isInstance(op)) {
                return codec;
            }
        }

        return null;
    }
}
