package org.brain4j.core.layer.impl.transformer.attention;

import org.brain4j.math.Tensors;
import org.brain4j.math.activation.impl.Softmax;
import org.brain4j.math.commons.Range;
import org.brain4j.math.data.StatesCache;
import org.brain4j.math.tensor.Tensor;
import org.brain4j.math.tensor.impl.GpuTensor;

/**
 * Applies causal multi-head attention with key-value caching.
 * Use it in decoders for autoregressive generation.
 *
 * <p>Accepts one input of shape {@code [batch, sequence, embedding]} with
 * the configured embedding width.
 */
public class MaskedMultiHeadAttention extends MultiHeadAttention {

    /**
     * Create attention without biases.
     */
    public MaskedMultiHeadAttention(int headCount, int modelDimension) {
        super(headCount, modelDimension);
    }

    /**
     * Create attention with the given config.
     */
    public MaskedMultiHeadAttention(Config config) {
        super(config);
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Tensor[] forward(StatesCache cache, Tensor... inputs) {
        Tensor weights = param("weights");
        Tensor bias = config.qkvBias() ? param("bias") : null;

        Tensor projected = inputs[0].linear(weights, bias);
        Tensor context = cache.isDecoding()
            ? cache.attend(this, projected, config.heads())
            : fullAttention(projected);

        Tensor outProjWeights = param("out_proj");
        Tensor outProjBias = config.outBias() ? param("out_bias") : null;

        return tensors(context.linear(outProjWeights, outProjBias));
    }

    private Tensor fullAttention(Tensor qkv) {
        int batch = qkv.shapeAt(0);
        int seqLength = qkv.shapeAt(1);
        int d = headDim;
        int heads = config.heads();
        int dim = config.embedDim();

        Range all = Range.all();
        Tensor q = qkv.slice(all, all, Range.interval(0, dim));
        Tensor k = qkv.slice(all, all, Range.interval(dim, 2 * dim));
        Tensor v = qkv.slice(all, all, Range.interval(2 * dim, 3 * dim));

        q = q.reshape(batch, seqLength, heads, d).transpose(1, 2);
        k = k.reshape(batch, seqLength, heads, d).transpose(1, 2);
        v = v.reshape(batch, seqLength, heads, d).transpose(1, 2);

        double normalizer = Math.sqrt(headDim);

        Tensor mask = Tensors.triangularMask(seqLength, seqLength);

        if (qkv instanceof GpuTensor gpu) {
            mask = mask.to(gpu.device());
        }

        Tensor kT = k.transpose();
        Tensor scores = q.matmul(kT).div(Tensors.scalar(normalizer));
        Tensor attentionMap = scores.add(mask);
        Tensor probabilities = attentionMap.activate(new Softmax());
        Tensor context = probabilities.matmul(v);
        context = context.transpose(1, 2);

        return context.reshape(batch, seqLength, config.embedDim());
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public MaskedMultiHeadAttention copy() {
        MaskedMultiHeadAttention copy = new MaskedMultiHeadAttention(config);
        copyParameters(copy);
        return copy;
    }
}
