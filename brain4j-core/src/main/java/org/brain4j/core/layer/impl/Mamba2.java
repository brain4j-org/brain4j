package org.brain4j.core.layer.impl;

import java.util.random.RandomGenerator;

import org.brain4j.math.Tensors;
import org.brain4j.math.operations.mamba.MambaState;
import org.brain4j.math.tensor.Tensor;

/** Mamba-2 convolves X, B and C together and shares one decay per head. */
public final class Mamba2 extends MambaLayer {

    public Mamba2(int stateSize, int headDim) {
        this(new Config(2, stateSize, 2, headDim, 4, 1));
    }

    public Mamba2(Config config) {
        super(config, 2);
    }

    static void buildMixer(MambaLayer layer, int model, int inner, int heads) {
        long channels = inner + 2L * layer.config.stateSize();
        checkSize(layer.config.convWidth(), channels);
        layer.projections(model, inner, inner + channels + heads);
        layer.convolution((int) channels);
        layer.registerParam("A_log", Tensors.zeros(heads));
        layer.registerParam("norm", Tensors.ones(inner));
    }

    static void initMixer(MambaLayer layer, RandomGenerator rng) {
        layer.initConvolution(rng);
        layer.param("A_log").fill(() -> Math.log(rng.nextDouble(1, 16)));
    }

    static Tensor mix(MambaLayer layer, Tensor projected, int inner, int heads, MambaState state) {
        int channels = inner + 2 * layer.config.stateSize();
        Tensor z = columns(projected, 0, inner);
        Tensor xbc = layer.convolve(columns(projected, inner, channels), state);
        Tensor x = columns(xbc, 0, inner);
        Tensor bc = columns(xbc, inner, 2 * layer.config.stateSize());
        Tensor dt = layer.timeStep(columns(projected, inner + channels, heads));
        Tensor y = layer.scan(state, x, z, bc, dt, layer.decay(state), null);
        return norm(y, layer.param("norm"));
    }
}
