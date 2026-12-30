package org.brain4j.core.codec.onnx;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.stream.IntStream;

import org.brain4j.core.importing.io.OnnxIO;
import org.brain4j.core.importing.onnx.ProtoOnnx.AttributeProto;
import org.brain4j.core.importing.onnx.ProtoOnnx.GraphProto;
import org.brain4j.core.importing.onnx.ProtoOnnx.NodeProto;
import org.brain4j.core.importing.onnx.ProtoOnnx.TensorProto;
import org.brain4j.core.importing.onnx.ProtoOnnx.TensorProto.DataType;
import org.brain4j.math.activation.impl.Linear;
import org.brain4j.math.commons.Range;
import org.brain4j.math.tensor.Shape;
import org.brain4j.math.tensor.autograd.Operation;
import org.brain4j.math.tensor.autograd.impl.ActivationOperation;
import org.brain4j.math.tensor.autograd.impl.AddOperation;
import org.brain4j.math.tensor.autograd.impl.BroadcastOperation;
import org.brain4j.math.tensor.autograd.impl.ConcatOperation;
import org.brain4j.math.tensor.autograd.impl.FlipOperation;
import org.brain4j.math.tensor.autograd.impl.MatMulOperation;
import org.brain4j.math.tensor.autograd.impl.ReshapeOperation;
import org.brain4j.math.tensor.autograd.impl.ScalarArithmeticOperation;
import org.brain4j.math.tensor.autograd.impl.ScalarArithmeticOperation.Kind;
import org.brain4j.math.tensor.autograd.impl.SliceOperation;
import org.brain4j.math.tensor.autograd.impl.SoftmaxOperation;
import org.brain4j.math.tensor.autograd.impl.SqueezeOperation;
import org.brain4j.math.tensor.autograd.impl.SumOperation;
import org.brain4j.math.tensor.autograd.impl.TransposeOperation;

import static org.brain4j.core.codec.onnx.TensorOnnxCodecs.attribute;
import static org.brain4j.core.codec.onnx.TensorOnnxCodecs.decimal;
import static org.brain4j.core.codec.onnx.TensorOnnxCodecs.integer;

/**
 * Lowers ONNX nodes to Brain4J operations once their input ranks are known.
 */
public final class OnnxGraphDecoder {

    private final Map<String, TensorProto> constants;
    private final Set<String> names = new HashSet<>();
    private final Set<String> indices = new HashSet<>();
    private final List<Step> steps = new ArrayList<>();
    private int nextName;

    /**
     * Reserves graph names and identifies casts used exclusively by embedding lookups.
     *
     * @param graph source graph
     * @param constants initializers and results of constant folding
     */
    public OnnxGraphDecoder(GraphProto graph, Map<String, TensorProto> constants) {
        this.constants = constants;
        names.addAll(constants.keySet());
        graph.getInputList().forEach(input -> names.add(input.getName()));
        Set<String> otherUses = new HashSet<>();
        graph.getOutputList().forEach(output -> otherUses.add(output.getName()));

        for (NodeProto node : graph.getNodeList()) {
            names.addAll(node.getOutputList());

            for (int i = 0; i < node.getInputCount(); i++) {
                if (node.getOpType().equals("Gather") && i == 1) {
                    indices.add(node.getInput(i));
                } else {
                    otherUses.add(node.getInput(i));
                }
            }
        }

        indices.removeAll(otherUses);
    }

    /**
     * A single operation and its named edges.
     */
    public record Step(Operation operation, List<String> inputs, String output) {}

    /**
     * Decodes the data edges, omitting inputs consumed as attributes.
     *
     * @param node ONNX operator
     * @param shapes runtime shapes of data inputs
     * @return the operations in execution order
     */
    public List<Step> decode(NodeProto node, Map<String, Shape> shapes) {
        if (node.getOutputCount() != 1) {
            throw new IllegalArgumentException("Expected one output for " + node.getOpType());
        }

        steps.clear();
        String x = node.getInput(0);
        String out = node.getOutput(0);
        Shape shape = shapes.get(x);
        int rank = shape.rank();

        switch (node.getOpType()) {
            case "Cast" -> {
                int to = integer(node, "to", 0);

                if (!indices.contains(out) || (to != DataType.INT64_VALUE && to != DataType.INT32_VALUE)) {
                    throw new IllegalArgumentException("Only integer casts for Gather indices are supported");
                }

                // Gather already converts float token IDs to integer offsets.
                add(out, new ActivationOperation(new Linear()), x);
            }
            case "Gather" -> {
                if (rank != 2) {
                    throw new IllegalArgumentException("Gather requires a two-dimensional embedding table");
                }

                String ids = node.getInput(1);
                Shape idShape = shapes.get(ids);

                if (idShape.rank() == 2) {
                    add(out, OnnxIO.decode(node), ids, x);
                } else {
                    int[] target = Arrays.copyOf(idShape.dims(), idShape.rank() + 1);
                    target[idShape.rank()] = shape.last();
                    String flat = add(temporary(), new ReshapeOperation(new int[] {1, -1}), ids);
                    String rows = add(temporary(), OnnxIO.decode(node), flat, x);
                    add(out, new ReshapeOperation(target), rows);
                }
            }
            case "Gemm" -> gemm(node, out);
            case "ReduceSum" -> reduceSum(node, x, out, rank);
            case "Concat" -> {
                ConcatOperation concat = new ConcatOperation(axis(integer(node, "axis", 0), rank));

                if (node.getInputCount() == 1) {
                    add(out, new ActivationOperation(new Linear()), x);
                }

                for (int i = 1; i < node.getInputCount(); i++) {
                    x = add(i == node.getInputCount() - 1 ? out : temporary(), concat, x, node.getInput(i));
                }
            }
            case "LayerNormalization", "RMSNormalization" -> {
                if (axis(integer(node, "axis", -1), rank) != rank - 1) {
                    throw new IllegalArgumentException("Only normalization over the last dimension is supported");
                }

                Operation norm = OnnxIO.decode(node);

                if (norm.requiredInputs() == 2) {
                    add(out, norm, x, node.getInput(1));
                } else {
                    String bias = present(node, 2) ? node.getInput(2) : zeroBias(shape.last());
                    add(out, norm, x, node.getInput(1), bias);
                }
            }
            case "Conv" -> {
                Operation conv = OnnxIO.decode(node);
                boolean bias = present(node, 2);
                String result = add(bias ? temporary() : out, conv, x, node.getInput(1));

                if (bias) {
                    String channels = add(temporary(), new ReshapeOperation(new int[] {1, -1, 1, 1}), node.getInput(2));
                    add(out, new AddOperation(), result, channels);
                }
            }
            case "Softmax" -> {
                int axis = axis(integer(node, "axis", -1), rank);

                if (axis != rank - 1) {
                    TransposeOperation swap = new TransposeOperation(axis, rank - 1);
                    String moved = add(temporary(), swap, x);
                    String normalized = add(temporary(), new SoftmaxOperation(1), moved);
                    add(out, swap, normalized);
                } else {
                    add(out, new SoftmaxOperation(1), x);
                }
            }
            case "Transpose" -> transpose(node, x, out, rank);
            case "Squeeze" -> squeeze(node, x, out, shape);
            case "Slice" -> add(out, present(node, 1) ? slice(node, shape) : OnnxIO.decode(node), x);
            case "Expand" -> {
                BroadcastOperation expand = (BroadcastOperation) OnnxIO.decode(node, constants);
                int[] dims = org.brain4j.math.broadcast.BroadcastOperation.mergeShapes(shape.dims(), expand.shape());
                add(out, new BroadcastOperation(dims), x);
            }
            default -> {
                Operation op = OnnxIO.decode(node, constants);

                if (op == null) {
                    throw new IllegalArgumentException("Unknown ONNX operation " + node.getOpType());
                }

                if (op.requiredInputs() == 1 && node.getInputCount() == 2 && constants.containsKey(node.getInput(1))) {
                    add(out, op, x);
                } else {
                    steps.add(new Step(op, node.getInputList(), out));
                }
            }
        }

        return List.copyOf(steps);
    }

    private String zeroBias(int features) {
        String name = temporary();
        TensorProto.Builder bias = TensorProto.newBuilder().setName(name).setDataType(DataType.FLOAT_VALUE)
            .addDims(features);

        for (int i = 0; i < features; i++) {
            bias.addFloatData(0);
        }

        constants.put(name, bias.build());
        return name;
    }

    private void reduceSum(NodeProto node, String x, String out, int rank) {
        int[] axes = present(node, 1) ? vector(node, 1) : new int[0];

        if (axes.length == 1) {
            axis(axes[0], rank);
            add(out, OnnxIO.decode(node, constants), x);
            return;
        }

        if (axes.length == 0 && integer(node, "noop_with_empty_axes", 0) == 0) {
            axes = IntStream.range(0, rank).toArray();
        }

        boolean keep = integer(node, "keepdims", 1) != 0;
        int[] sorted = Arrays.stream(axes).map(i -> axis(i, rank)).sorted().toArray();
        List<Operation> operations = new ArrayList<>();

        for (int i = sorted.length - 1; i >= 0; i--) {
            if (i > 0 && sorted[i] == sorted[i - 1]) {
                throw new IllegalArgumentException("Repeated ReduceSum axis");
            }

            operations.add(new SumOperation(sorted[i], keep));
        }

        chain(operations, x, out);
    }

    private void gemm(NodeProto node, String out) {
        String a = node.getInput(0);
        String b = node.getInput(1);

        if (integer(node, "transA", 0) != 0) {
            a = add(temporary(), new TransposeOperation(0, 1), a);
        }

        if (integer(node, "transB", 0) != 0) {
            b = add(temporary(), new TransposeOperation(0, 1), b);
        }

        float alpha = decimal(node, "alpha", 1);
        float beta = decimal(node, "beta", 1);
        boolean bias = present(node, 2);
        String product = add(bias || alpha != 1 ? temporary() : out, new MatMulOperation(), a, b);

        if (alpha != 1) {
            product = add(bias ? temporary() : out, new ScalarArithmeticOperation(Kind.MULTIPLY, alpha), product);
        }

        if (bias) {
            String c = node.getInput(2);

            if (beta != 1) {
                c = add(temporary(), new ScalarArithmeticOperation(Kind.MULTIPLY, beta), c);
            }

            add(out, new AddOperation(), product, c);
        }
    }

    private void transpose(NodeProto node, String x, String out, int rank) {
        AttributeProto perm = attribute(node, "perm");

        if (perm == null && node.getAttributeCount() > 0) {
            add(out, OnnxIO.decode(node), x);
            return;
        }

        int[] axes = IntStream.range(0, rank).toArray();
        List<Operation> swaps = new ArrayList<>();

        if (perm != null && perm.getIntsCount() != rank) {
            throw new IllegalArgumentException("Transpose permutation must match input rank");
        }

        for (int i = 0; i < rank; i++) {
            long target = perm == null ? rank - 1 - i : perm.getInts(i);
            int j = i;

            while (j < rank && axes[j] != target) {
                j++;
            }

            if (j == rank) {
                throw new IllegalArgumentException("Invalid Transpose permutation");
            }

            if (j != i) {
                swaps.add(new TransposeOperation(i, j));
                axes[j] = axes[i];
            }
        }

        chain(swaps, x, out);
    }

    private void squeeze(NodeProto node, String x, String out, Shape shape) {
        if (!present(node, 1)) {
            add(out, OnnxIO.decode(node), x);
            return;
        }

        int[] axes = Arrays.stream(vector(node, 1)).map(i -> axis(i, shape.rank())).sorted().toArray();
        List<Operation> operations = new ArrayList<>();

        for (int i = axes.length - 1; i >= 0; i--) {
            if (shape.dim(axes[i]) != 1 || (i > 0 && axes[i] == axes[i - 1])) {
                throw new IllegalArgumentException("Invalid Squeeze axis " + axes[i]);
            }

            operations.add(new SqueezeOperation(axes[i]));
        }

        chain(operations, x, out);
    }

    private Operation slice(NodeProto node, Shape shape) {
        int rank = shape.rank();
        int[] starts = vector(node, 1);
        int[] ends = vector(node, 2);
        int[] axes = present(node, 3) ? vector(node, 3) : IntStream.range(0, starts.length).toArray();
        int[] strides = present(node, 4) ? vector(node, 4) : null;

        if (starts.length != axes.length || ends.length != axes.length || (strides != null && strides.length != axes.length)) {
            throw new IllegalArgumentException("Inconsistent Slice parameter lengths");
        }

        Range[] ranges = new Range[rank];
        int reversed = 0;

        for (int i = 0; i < axes.length; i++) {
            int dim = axis(axes[i], rank);
            int step = strides == null ? 1 : strides[i];

            if (ranges[dim] != null) {
                throw new IllegalArgumentException("Repeated Slice axis " + dim);
            }

            if (step == -1 && starts[i] == -1 && ends[i] == Integer.MIN_VALUE && dim >= rank - 2) {
                reversed++;
            } else if (step <= 0) {
                throw new IllegalArgumentException("Unsupported Slice step " + step);
            }

            int size = shape.dim(dim);
            int start = starts[i] < 0 ? Math.max(0, size + starts[i]) : Math.min(size, starts[i]);
            int end = ends[i] < 0 ? Math.max(0, size + ends[i]) : ends[i];
            ranges[dim] = new Range(start, end, step);
        }

        if (reversed == 0) {
            return new SliceOperation(ranges);
        }

        if (reversed == axes.length && reversed == Math.min(rank, 2)) {
            return new FlipOperation();
        }

        throw new IllegalArgumentException("Flip requires the last two axes");
    }

    private void chain(List<Operation> operations, String x, String out) {
        if (operations.isEmpty()) {
            add(out, new ActivationOperation(new Linear()), x);
        }

        for (int i = 0; i < operations.size(); i++) {
            x = add(i == operations.size() - 1 ? out : temporary(), operations.get(i), x);
        }
    }

    private String add(String output, Operation op, String... inputs) {
        steps.add(new Step(op, List.of(inputs), output));
        return output;
    }

    private String temporary() {
        String name;

        do {
            name = "brain4j_" + nextName++;
        } while (!names.add(name));

        return name;
    }

    private int[] vector(NodeProto node, int index) {
        TensorProto tensor = constants.get(node.getInput(index));

        if (tensor == null) {
            throw new IllegalArgumentException(node.getOpType() + " requires a constant input at index " + index);
        }

        boolean bounds = node.getOpType().equals("Slice") && index <= 2;
        return ConstantInputCodec.integers(tensor, bounds);
    }

    private static boolean present(NodeProto node, int index) {
        return index < node.getInputCount() && !node.getInput(index).isEmpty();
    }

    private static int axis(int axis, int rank) {
        if (axis < -rank || axis >= rank) {
            throw new IllegalArgumentException("Invalid axis " + axis + " for rank " + rank);
        }

        return axis < 0 ? axis + rank : axis;
    }
}
