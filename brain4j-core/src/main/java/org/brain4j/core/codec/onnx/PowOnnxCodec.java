package org.brain4j.core.codec.onnx;

import org.brain4j.core.importing.onnx.ProtoOnnx.NodeProto;
import org.brain4j.core.importing.onnx.ProtoOnnx.TensorProto;
import org.brain4j.math.tensor.autograd.impl.ScalarPowOperation;

/**
 * Encodes and decodes a power with a scalar exponent.
 */
public class PowOnnxCodec extends ConstantInputCodec<ScalarPowOperation> {

    /**
     * {@inheritDoc}
     */
    @Override
    public String type() {
        return "Pow";
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Class<ScalarPowOperation> targetClass() {
        return ScalarPowOperation.class;
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public TensorProto.Builder parameter(ScalarPowOperation operation) {
        return TensorProto.newBuilder()
            .setDataType(TensorProto.DataType.DOUBLE_VALUE)
            .addDoubleData(operation.exponent());
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public ScalarPowOperation decode(NodeProto node, TensorProto parameter) {
        return new ScalarPowOperation(scalar(parameter));
    }
}
