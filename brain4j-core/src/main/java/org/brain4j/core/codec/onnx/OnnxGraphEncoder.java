package org.brain4j.core.codec.onnx;

import java.util.Arrays;
import java.util.stream.IntStream;

import org.brain4j.core.importing.io.OnnxIO;
import org.brain4j.core.importing.onnx.ProtoOnnx.AttributeProto;
import org.brain4j.core.importing.onnx.ProtoOnnx.GraphProto;
import org.brain4j.core.importing.onnx.ProtoOnnx.NodeProto;
import org.brain4j.core.importing.onnx.ProtoOnnx.TensorProto;
import org.brain4j.core.importing.onnx.ProtoOnnx.TensorProto.DataType;
import org.brain4j.math.activation.impl.Softmax;
import org.brain4j.math.activation.impl.Swish;
import org.brain4j.math.commons.Range;
import org.brain4j.math.tensor.Shape;
import org.brain4j.math.tensor.autograd.Operation;
import org.brain4j.math.tensor.autograd.impl.ActivationOperation;
import org.brain4j.math.tensor.autograd.impl.FlipOperation;
import org.brain4j.math.tensor.autograd.impl.GatherOperation;
import org.brain4j.math.tensor.autograd.impl.ReshapeOperation;
import org.brain4j.math.tensor.autograd.impl.SliceOperation;
import org.brain4j.math.tensor.autograd.impl.SoftmaxOperation;
import org.brain4j.math.tensor.autograd.impl.SqueezeOperation;
import org.brain4j.math.tensor.autograd.impl.TransposeOperation;

/**
 * Writes operators that need input shapes, auxiliary nodes or graph-owned constants.
 */
public final class OnnxGraphEncoder {

    private OnnxGraphEncoder() {}

    /**
     * Selects the lowest supported opset containing all emitted operators.
     *
     * @param graph graph to serialize
     * @return the required default-domain opset
     */
    public static int opset(GraphProto.Builder graph) {
        int version = 13;

        for (NodeProto node : graph.getNodeList()) {
            int required = switch (node.getOpType()) {
                case "LayerNormalization" -> 17;
                case "Mish" -> 18;
                case "Gelu" -> 20;
                case "RMSNormalization" -> 23;
                default -> 13;
            };

            version = Math.max(version, required);
        }

        return version;
    }

    /**
     * Appends an operation after its producers.
     *
     * @param operation traced operation
     * @param shape shape of the first Brain4J input
     * @param node named node with input and output names
     * @param graph destination graph
     */
    public static void append(Operation operation, Shape shape, NodeProto.Builder node, GraphProto.Builder graph) {
        switch (operation) {
            case TransposeOperation transpose -> {
                if (shape.rank() == 1) {
                    node.setOpType("Reshape");
                    vector(node, graph, "shape", 1, -1);
                } else {
                    transpose(node, transpose, shape);
                }
            }
            case SliceOperation slice -> slice(node, graph, slice.ranges());
            case FlipOperation ignored -> flip(node, graph, shape.rank());
            case SqueezeOperation squeeze -> {
                if (squeeze.dim() != Integer.MAX_VALUE) {
                    if (shape.dim(squeeze.dim()) == 1) {
                        vector(node, graph, "axes", squeeze.dim());
                    } else {
                        node.setOpType("Identity");
                    }
                }
            }
            case ReshapeOperation reshape -> {
                int[] dims = reshape.newShape().clone();

                if (shape.rank() > 1 && dims.length > 1 && shape.dim(0) == 1 && dims[0] == 1) {
                    dims[0] = 0;
                }

                vector(node, graph, "shape", dims);
            }
            case GatherOperation ignored -> {
                String indices = node.getName() + "_indices";
                NodeProto.Builder cast = NodeProto.newBuilder().setName(indices).setOpType("Cast")
                    .addInput(node.getInput(0)).addOutput(indices);
                TensorOnnxCodecs.integer(cast, "to", DataType.INT64_VALUE);
                graph.addNode(cast);
                node.setInput(0, node.getInput(1)).setInput(1, indices);
            }
            case ActivationOperation(Swish ignored) -> {
                String sigmoid = node.getName() + "_sigmoid";
                graph.addNode(NodeProto.newBuilder().setName(sigmoid).setOpType("Sigmoid")
                    .addInput(node.getInput(0)).addOutput(sigmoid));
                node.setOpType("Mul").addInput(sigmoid);
            }
            case ActivationOperation(Softmax softmax) -> softmax(node, graph, softmax.temperature());
            case SoftmaxOperation softmax -> softmax(node, graph, softmax.temperature());
            default -> OnnxIO.encode(operation, node, graph);
        }

        graph.addNode(node);
    }

    private static void softmax(NodeProto.Builder node, GraphProto.Builder graph, double temperature) {
        if (temperature == 1.0) {
            return;
        }

        String value = node.getName() + "_temperature";
        String scaled = node.getName() + "_scaled";
        graph.addInitializer(TensorProto.newBuilder().setName(value)
            .setDataType(DataType.FLOAT_VALUE).addFloatData((float) temperature));
        graph.addNode(NodeProto.newBuilder().setName(scaled).setOpType("Div")
            .addInput(node.getInput(0)).addInput(value).addOutput(scaled));
        node.setInput(0, scaled);
    }

    private static void transpose(NodeProto.Builder node, TransposeOperation op, Shape shape) {
        int[] axes = IntStream.range(0, shape.rank()).toArray();
        int a = Math.floorMod(op.dim1(), axes.length);
        int b = Math.floorMod(op.dim2(), axes.length);
        axes[a] = b;
        axes[b] = a;
        AttributeProto.Builder perm = AttributeProto.newBuilder()
            .setName("perm").setType(AttributeProto.AttributeType.INTS);

        for (int axis : axes) {
            perm.addInts(axis);
        }

        node.addAttribute(perm);
    }

    private static void slice(NodeProto.Builder node, GraphProto.Builder graph, Range[] ranges) {
        int length = ranges.length;
        int[] starts = new int[length];
        int[] ends = new int[length];
        int[] steps = new int[length];

        for (int i = 0; i < length; i++) {
            Range range = ranges[i] == null ? Range.all() : ranges[i];
            starts[i] = range.start();
            ends[i] = range.end();
            steps[i] = range.step();
        }

        vector(node, graph, "starts", starts);
        vector(node, graph, "ends", ends);
        vector(node, graph, "axes", IntStream.range(0, length).toArray());
        vector(node, graph, "steps", steps);
    }

    private static void flip(NodeProto.Builder node, GraphProto.Builder graph, int rank) {
        int[] axes = IntStream.range(Math.max(rank - 2, 0), rank).toArray();
        int[] negative = new int[axes.length];
        int[] ends = new int[axes.length];
        Arrays.fill(negative, -1);
        Arrays.fill(ends, Integer.MIN_VALUE);
        vector(node, graph, "starts", negative);
        vector(node, graph, "ends", ends);
        vector(node, graph, "axes", axes);
        vector(node, graph, "steps", negative);
    }

    private static void vector(NodeProto.Builder node, GraphProto.Builder graph, String suffix, int... values) {
        String name = node.getName() + "_" + suffix;
        graph.addInitializer(ConstantInputCodec.integers(values).setName(name));
        node.addInput(name);
    }
}
