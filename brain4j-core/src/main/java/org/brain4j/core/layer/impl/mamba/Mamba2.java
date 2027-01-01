package org.brain4j.core.layer.impl.mamba;

import java.util.random.RandomGenerator;

import org.brain4j.math.Tensors;
import org.brain4j.math.operations.mamba.MambaState;
import org.brain4j.math.tensor.Tensor;

/**
 * Convolves the input and state projections together and shares one decay per head.
 *
 * <p>Accepts one input of shape {@code [batch, time, model]} and returns the same
 * shape. The expanded model width must be divisible by the head dimension.
 */
public final class Mamba2 extends MambaLayer {

    private static final double MIN_INITIAL_DECAY = 1;
    private static final double MAX_INITIAL_DECAY = 16;

    /**
     * Creates a Mamba-2 mixer with expansion factor two and four convolution taps.
     *
     * @param stateSize positive state width per channel
     * @param headDim positive number of channels per head
     * @throws IllegalArgumentException if either dimension is not positive
     */
    public Mamba2(int stateSize, int headDim) {
        this(new Config(2, stateSize, 2, headDim, 4, 1));
    }

    /**
     * Creates a Mamba-2 mixer with a custom configuration.
     *
     * @param config configuration for version {@code 2}
     * @throws IllegalArgumentException if the configuration is for a different version
     * @throws NullPointerException if the configuration is {@code null}
     */
    public Mamba2(Config config) {
        super(config, 2);
    }

    /**
     * {@inheritDoc}
     */
    @Override
    protected Mamba2 copyMixer() {
        return new Mamba2(config());
    }

    /**
     * {@inheritDoc}
     */
    @Override
    protected void buildMixer(int model, int inner, int heads) {
        long channels = inner + 2L * config().stateSize();
        checkSize(config().convWidth(), channels);

        registerProj(model, inner, inner + channels + heads);
        registerConv((int) channels);
        registerParam("A_log", Tensors.zeros(heads));
        registerParam("norm", Tensors.ones(inner));
    }

    /**
     * {@inheritDoc}
     */
    @Override
    protected void initMixer(RandomGenerator rng) {
        initConvolution(rng);
        param("A_log").fill(() -> Math.log(rng.nextDouble(MIN_INITIAL_DECAY, MAX_INITIAL_DECAY)));
    }

    /**
     * {@inheritDoc}
     */
    @Override
    protected Tensor mix(Tensor projected, int inner, int heads, MambaState state) {
        int stateSize = config().stateSize();
        int channels = inner + 2 * stateSize;

        Tensor gate = columns(projected, 0, inner);
        Tensor convolved = convolve(columns(projected, inner, channels), state);
        Tensor input = columns(convolved, 0, inner);

        Tensor bc = columns(convolved, inner, 2 * stateSize);
        Tensor dt = timeStep(columns(projected, inner + channels, heads));
        Tensor output = scan(state, input, gate, bc, dt, decay(state), null);

        return rmsNormalize(output, param("norm"));
    }
}
