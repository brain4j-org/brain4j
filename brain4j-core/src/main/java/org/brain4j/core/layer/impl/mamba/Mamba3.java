package org.brain4j.core.layer.impl.mamba;

import java.util.random.RandomGenerator;

import org.brain4j.math.Tensors;
import org.brain4j.math.activation.Activations;
import org.brain4j.math.gpu.device.Device;
import org.brain4j.math.operations.mamba.MambaRotary;
import org.brain4j.math.operations.mamba.MambaState;
import org.brain4j.math.tensor.Tensor;
import org.brain4j.math.tensor.impl.GpuTensor;

/**
 * Rotates the B and C projections and integrates successive inputs with an exponential trapezoidal rule.
 *
 * <p>Accepts one input of shape {@code [batch, time, model]} and returns the same
 * shape. The expanded model width must be divisible by the head dimension.
 * Rank one uses a single stream. Higher ranks share the recurrent state across streams.
 */
public final class Mamba3 extends MambaLayer {

    private static final double MIN_DECAY = 1e-4;

    /**
     * Creates a Mamba-3 mixer with expansion factor two.
     *
     * @param stateSize even state width per channel, at least four
     * @param headDim positive number of channels per head
     * @param mimoRank positive number of input and output streams per head
     * @throws IllegalArgumentException if the state size, head dimension or rank is invalid
     */
    public Mamba3(int stateSize, int headDim, int mimoRank) {
        this(new Config(3, stateSize, 2, headDim, 0, mimoRank));
    }

    /**
     * Creates a Mamba-3 mixer with a custom configuration.
     *
     * @param config configuration for version {@code 3}
     * @throws IllegalArgumentException if the configuration is for a different version
     * @throws NullPointerException if the configuration is {@code null}
     */
    public Mamba3(Config config) {
        super(config, 3);
    }

    /**
     * {@inheritDoc}
     */
    @Override
    protected Mamba3 copyMixer() {
        return new Mamba3(config());
    }

    /**
     * {@inheritDoc}
     */
    @Override
    protected void buildMixer(int model, int inner, int heads) {
        int stateSize = config().stateSize();
        int rank = config().mimoRank();
        int headDim = config().headDim();

        checkSize(heads, 2L * rank * stateSize);
        checkSize(rank, inner);

        registerProj(model, inner, 2L * inner + 2L * rank * stateSize + 3L * heads + stateSize / 4);
        registerParam("bc_norm", Tensors.ones(2, 1, stateSize));
        registerParam("bc_bias", Tensors.ones(2, rank, heads, stateSize));

        if (rank > 1) {
            registerParam("mimo_x", Tensors.zeros(rank, heads, headDim).fill(1f / rank));
            registerParam("mimo_z", Tensors.ones(rank, heads, headDim));
            registerParam("mimo_o", Tensors.zeros(rank, heads, headDim).fill(1f / rank));
        }
    }

    /**
     * {@inheritDoc}
     * <p>The variant-specific weights are initialized when they are registered.
     */
    @Override
    protected void initMixer(RandomGenerator rng) {
    }

    /**
     * {@inheritDoc}
     * <p>The cache retains rotary phases and the previous recurrence input.
     */
    @Override
    protected MambaState initialState(Device device, int batch, int inner, int heads) {
        return MambaState.rotary(device, batch, inner, config().stateSize(), heads);
    }

    /**
     * {@inheritDoc}
     */
    @Override
    protected Tensor mix(Tensor projected, int inner, int heads, MambaState state) {
        int batch = projected.shapeAt(0);
        int time = projected.shapeAt(1);
        int stateSize = config().stateSize();
        int rank = config().mimoRank();
        int bcWidth = 2 * rank * stateSize;

        Tensor gate = columns(projected, 0, inner);
        Tensor input = columns(projected, inner, inner);
        Tensor bc = columns(projected, 2 * inner, bcWidth);

        int offset = 2 * inner + bcWidth;
        Tensor dt = timeStep(columns(projected, offset, heads));
        Tensor decay = columns(projected, offset + heads, heads);

        if (!(decay instanceof GpuTensor)) {
            decay = decay.map(
                    value -> value >= 0 ? -1 - value : -Math.max(MIN_DECAY, 1 / (1 - value)),
                    value -> value >= 0 ? -1 : 1 / (1 - value) < MIN_DECAY ? 0 : -1 / ((1 - value) * (1 - value)));
        }

        Tensor lambda = columns(projected, offset + 2 * heads, heads).activate(Activations.SIGMOID.function());
        int angleWidth = stateSize / 4;

        Tensor angles = columns(projected, offset + 3 * heads, angleWidth);
        Tensor scale = param("bc_norm").broadcast(new int[] {2, rank, stateSize});

        bc = rmsNormalize(bc.reshape(batch * time, 2, rank, stateSize), scale)
                .reshape(batch, time, 2, rank, 1, stateSize)
                .broadcast(new int[] {batch, time, 2, rank, heads, stateSize})
                .add(param("bc_bias"));

        Tensor increments = angles.activate(Activations.TANH.function()).mul(Math.PI)
                .reshape(batch, time, 1, angleWidth)
                .broadcast(new int[] {batch, time, heads, angleWidth})
                .mul(dt.reshape(batch, time, heads, 1));

        bc = new MambaRotary(state).apply(bc, increments);
        return scan(state, input, gate, bc, dt, decay, lambda);
    }
}
