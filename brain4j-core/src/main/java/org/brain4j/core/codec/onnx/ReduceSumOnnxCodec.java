package org.brain4j.core.codec.onnx;

import org.brain4j.core.importing.onnx.ProtoOnnx.AttributeProto;
import org.brain4j.core.importing.onnx.ProtoOnnx.NodeProto;
import org.brain4j.core.importing.onnx.ProtoOnnx.TensorProto;
import org.brain4j.math.tensor.autograd.impl.SumOperation;

/**
 * Maps a single-axis sum to opset 13 ReduceSum.
 */
public class ReduceSumOnnxCodec extends ConstantInputCodec<SumOperation> {

    /**
     * {@inheritDoc}
     */
    @Override
    public String type() {
        return "ReduceSum";
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Class<SumOperation> targetClass() {
        return SumOperation.class;
    }

    @Override
    void encodeAttributes(SumOperation operation, NodeProto.Builder builder) {
        builder.addAttribute(AttributeProto.newBuilder()
            .setName("keepdims")
            .setType(AttributeProto.AttributeType.INT)
            .setI(operation.keepDim() ? 1 : 0));
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public TensorProto.Builder parameter(SumOperation operation) {
        return integers(operation.dimension());
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public SumOperation decode(NodeProto node, TensorProto parameter) {
        int[] axes = integers(parameter);

        if (axes.length != 1) {
            throw new IllegalArgumentException("Brain4J requires exactly one ReduceSum axis");
        }

        boolean keepDim = true;

        for (AttributeProto attribute : node.getAttributeList()) {
            if (attribute.getName().equals("keepdims")) {
                keepDim = attribute.getI() != 0;
            }
        }

        return new SumOperation(axes[0], keepDim);
    }
}
