package org.brain4j.core.codec.onnx;

import org.brain4j.core.codec.OnnxCodec;
import org.brain4j.core.importing.onnx.ProtoOnnx.AttributeProto;
import org.brain4j.core.importing.onnx.ProtoOnnx.NodeProto;
import org.brain4j.math.tensor.autograd.impl.GemmOperation;

/**
 * ONNX codec for {@link GemmOperation}.
 */
public class GemmOnnxCodec implements OnnxCodec<GemmOperation> {
    /**
     * {@inheritDoc}
     */
    @Override
    public String type() {
        return "Gemm";
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Class<GemmOperation> targetClass() {
        return GemmOperation.class;
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public void encode(GemmOperation op, NodeProto.Builder builder) {
        var config = op.config();
        builder.addAttribute(AttributeProto.newBuilder().setName("transA")
            .setType(AttributeProto.AttributeType.INT).setI(config.transA() ? 1 : 0));
        builder.addAttribute(AttributeProto.newBuilder().setName("transB")
            .setType(AttributeProto.AttributeType.INT).setI(config.transB() ? 1 : 0));
        builder.addAttribute(AttributeProto.newBuilder().setName("alpha")
            .setType(AttributeProto.AttributeType.FLOAT).setF(config.alpha()));
        builder.addAttribute(AttributeProto.newBuilder().setName("beta")
            .setType(AttributeProto.AttributeType.FLOAT).setF(config.beta()));
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public GemmOperation decode(NodeProto node) {
        if (node.getInputCount() < 2 || node.getInputCount() > 3) {
            throw new IllegalArgumentException("Gemm requires two or three inputs");
        }

        boolean transA = false, transB = false;
        float alpha = 1, beta = 1;
        for (AttributeProto attr : node.getAttributeList()) {
            switch (attr.getName()) {
                case "transA" -> transA = attr.getI() != 0;
                case "transB" -> transB = attr.getI() != 0;
                case "alpha" -> alpha = attr.getF();
                case "beta" -> beta = attr.getF();
            }
        }

        boolean hasBias = node.getInputCount() == 3 && !node.getInput(2).isEmpty();
        return new GemmOperation(new GemmOperation.Config(transA, transB, alpha, beta, hasBias));
    }
}
