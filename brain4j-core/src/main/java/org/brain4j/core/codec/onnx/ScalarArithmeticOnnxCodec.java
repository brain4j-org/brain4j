package org.brain4j.core.codec.onnx;

import org.brain4j.core.importing.onnx.ProtoOnnx.NodeProto;
import org.brain4j.core.importing.onnx.ProtoOnnx.StringStringEntryProto;
import org.brain4j.core.importing.onnx.ProtoOnnx.TensorProto;
import org.brain4j.math.tensor.autograd.impl.ScalarArithmeticOperation;

/**
 * Encodes and decodes arithmetic with a scalar right operand.
 */
public class ScalarArithmeticOnnxCodec extends ConstantInputCodec<ScalarArithmeticOperation> {

    private static final String ORIGINAL_VALUE = "org.brain4j.scalar";

    private final ScalarArithmeticOperation.Kind kind;

    /**
     * Selects the scalar operation represented by this codec.
     *
     * @param kind arithmetic operation
     */
    public ScalarArithmeticOnnxCodec(ScalarArithmeticOperation.Kind kind) {
        this.kind = kind;
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public String type() {
        return switch (kind) {
            case ADD -> "Add";
            case SUBTRACT -> "Sub";
            case MULTIPLY -> "Mul";
            case DIVIDE -> "Div";
        };
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Class<ScalarArithmeticOperation> targetClass() {
        return ScalarArithmeticOperation.class;
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public TensorProto.Builder parameter(ScalarArithmeticOperation operation) {
        // ONNX arithmetic requires both inputs to have the same element type.
        float value = (float) operation.value();
        TensorProto.Builder tensor = TensorProto.newBuilder()
            .setDataType(TensorProto.DataType.FLOAT_VALUE)
            .addFloatData(value);

        if (Double.compare(value, operation.value()) != 0) {
            tensor.addMetadataProps(StringStringEntryProto.newBuilder()
                .setKey(ORIGINAL_VALUE)
                .setValue(Double.toString(operation.value())));
        }

        return tensor;
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public ScalarArithmeticOperation decode(NodeProto node, TensorProto parameter) {
        double value = scalar(parameter);

        for (StringStringEntryProto property : parameter.getMetadataPropsList()) {
            if (property.getKey().equals(ORIGINAL_VALUE)) {
                double original = Double.parseDouble(property.getValue());

                if (Double.compare((float) original, value) == 0) {
                    value = original;
                }
            }
        }

        return new ScalarArithmeticOperation(kind, value);
    }
}
