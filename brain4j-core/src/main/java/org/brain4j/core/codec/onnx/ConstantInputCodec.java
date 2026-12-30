package org.brain4j.core.codec.onnx;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;

import org.brain4j.core.codec.OnnxCodec;
import org.brain4j.core.importing.onnx.ProtoOnnx.GraphProto;
import org.brain4j.core.importing.onnx.ProtoOnnx.NodeProto;
import org.brain4j.core.importing.onnx.ProtoOnnx.TensorProto;
import org.brain4j.core.importing.onnx.ProtoOnnx.TensorProto.DataType;
import org.brain4j.math.tensor.autograd.Operation;

/**
 * Maps a unary operation whose parameter is the second input of an ONNX node.
 *
 * @param <T> operation with a constant parameter
 */
public abstract class ConstantInputCodec<T extends Operation> implements OnnxCodec<T> {

    /**
     * Encodes the constant following the data input.
     *
     * @param operation operation to export
     * @return the unnamed initializer
     */
    public abstract TensorProto.Builder parameter(T operation);

    /**
     * Restores the operation from its attributes and constant input.
     *
     * @param node ONNX node
     * @param parameter resolved second input
     * @return the unary operation
     */
    public abstract T decode(NodeProto node, TensorProto parameter);

    /**
     * {@inheritDoc}
     */
    @Override
    public void encode(T operation, NodeProto.Builder builder) {
        throw new IllegalArgumentException(type() + " requires a graph to store its constant input");
    }

    /**
     * Appends the parameter after the data input and stores it in the graph.
     *
     * @param operation operation to export
     * @param builder named node with its data input
     * @param graph graph owning the initializer
     */
    public final void encode(T operation, NodeProto.Builder builder, GraphProto.Builder graph) {
        String name = builder.getName() + "_parameter";
        graph.addInitializer(parameter(operation).setName(name));
        builder.addInput(name);
        encodeAttributes(operation, builder);
    }

    void encodeAttributes(T operation, NodeProto.Builder builder) {}

    /**
     * {@inheritDoc}
     */
    @Override
    public T decode(NodeProto node) {
        throw new IllegalArgumentException(type() + " requires a constant second input");
    }

    static TensorProto.Builder integers(int... values) {
        TensorProto.Builder tensor = TensorProto.newBuilder()
            .setDataType(DataType.INT64_VALUE)
            .addDims(values.length);

        for (int value : values) {
            tensor.addInt64Data(value);
        }

        return tensor;
    }

    static int[] integers(TensorProto tensor) {
        return integers(tensor, false);
    }

    static int[] integers(TensorProto tensor, boolean sliceBounds) {
        if (tensor.getDataType() != DataType.INT64_VALUE || tensor.getDimsCount() != 1) {
            throw new IllegalArgumentException("Expected an INT64 vector for " + tensor.getName());
        }

        int count = Math.toIntExact(tensor.getDims(0));
        ByteBuffer raw = rawData(tensor, count, Long.BYTES, tensor.getInt64DataCount());
        int[] values = new int[count];

        for (int i = 0; i < count; i++) {
            long value = raw.hasRemaining() ? raw.getLong() : tensor.getInt64Data(i);
            // ONNX uses INT64_MIN and INT64_MAX as open Slice bounds.
            values[i] = sliceBounds ? Math.clamp(value, Integer.MIN_VALUE, Integer.MAX_VALUE) : Math.toIntExact(value);
        }

        return values;
    }

    static double scalar(TensorProto tensor) {
        if (tensor.getDimsCount() != 0) {
            throw new IllegalArgumentException("Expected a scalar for " + tensor.getName());
        }

        return switch (tensor.getDataType()) {
            case DataType.FLOAT_VALUE -> {
                ByteBuffer raw = rawData(tensor, 1, Float.BYTES, tensor.getFloatDataCount());
                yield raw.hasRemaining() ? raw.getFloat() : tensor.getFloatData(0);
            }
            case DataType.DOUBLE_VALUE -> {
                ByteBuffer raw = rawData(tensor, 1, Double.BYTES, tensor.getDoubleDataCount());
                yield raw.hasRemaining() ? raw.getDouble() : tensor.getDoubleData(0);
            }
            case DataType.INT32_VALUE -> {
                ByteBuffer raw = rawData(tensor, 1, Integer.BYTES, tensor.getInt32DataCount());
                yield raw.hasRemaining() ? raw.getInt() : tensor.getInt32Data(0);
            }
            case DataType.INT64_VALUE -> {
                ByteBuffer raw = rawData(tensor, 1, Long.BYTES, tensor.getInt64DataCount());
                yield raw.hasRemaining() ? raw.getLong() : tensor.getInt64Data(0);
            }
            default -> throw new IllegalArgumentException("Unsupported scalar type for " + tensor.getName());
        };
    }

    private static ByteBuffer rawData(TensorProto tensor, int count, int width, int typedCount) {
        ByteBuffer raw = tensor.getRawData().asReadOnlyByteBuffer().order(ByteOrder.LITTLE_ENDIAN);
        boolean valid = raw.hasRemaining() ? raw.remaining() == (long) count * width : typedCount == count;

        if (!valid) {
            throw new IllegalArgumentException("Invalid constant data length for " + tensor.getName());
        }

        return raw;
    }
}
