package org.brain4j.core.codec.onnx;

import org.brain4j.core.importing.onnx.ProtoOnnx.NodeProto;
import org.brain4j.core.importing.onnx.ProtoOnnx.TensorProto;
import org.brain4j.math.tensor.autograd.impl.BroadcastOperation;

/**
 * Encodes and decodes a broadcast to a constant target shape.
 */
public class ExpandOnnxCodec extends ConstantInputCodec<BroadcastOperation> {

    /**
     * {@inheritDoc}
     */
    @Override
    public String type() {
        return "Expand";
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Class<BroadcastOperation> targetClass() {
        return BroadcastOperation.class;
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public TensorProto.Builder parameter(BroadcastOperation operation) {
        return integers(operation.shape());
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public BroadcastOperation decode(NodeProto node, TensorProto parameter) {
        return new BroadcastOperation(integers(parameter));
    }
}
