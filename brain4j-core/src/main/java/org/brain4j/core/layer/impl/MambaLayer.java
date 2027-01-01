package org.brain4j.core.layer.impl;

import java.util.List;
import java.util.Objects;
import java.util.random.RandomGenerator;

import org.brain4j.core.layer.Layer;
import org.brain4j.math.Tensors;
import org.brain4j.math.activation.Activations;
import org.brain4j.math.data.StatesCache;
import org.brain4j.math.gpu.device.Device;
import org.brain4j.math.operations.mamba.MambaDepthwise;
import org.brain4j.math.operations.mamba.MambaScan;
import org.brain4j.math.operations.mamba.MambaState;
import org.brain4j.math.tensor.Shape;
import org.brain4j.math.tensor.Tensor;
import org.brain4j.math.tensor.impl.CpuTensor;
import org.brain4j.math.tensor.impl.GpuTensor;
import org.brain4j.math.weightsinit.impl.UniformXavierInit;

import static org.brain4j.math.commons.Range.all;
import static org.brain4j.math.commons.Range.interval;

/**
 * Causal mixer on [batch, time, model]. Use [time, model] in a model layout.
 * Set time to -1 in the layout to accept variable-length inputs.
 * Each factory doubles the model width internally and returns the original shape.
 * For incremental prediction, advance the decoding cache once per chunk after all layers run.
 * The caller supplies any residual connection and pre-normalization.
 */
public sealed class MambaLayer extends Layer permits Mamba1, Mamba2, Mamba3 {

    public record Config(int version, int stateSize, int expand, int headDim, int convWidth, int mimoRank) {
        public Config {
            if (version < 1 || version > 3 || stateSize < 1 || expand < 1 || headDim < 1 || mimoRank < 1) {
                throw new IllegalArgumentException("Expected Mamba version 1, 2 or 3 and positive dimensions");
            }
            if (version == 1 && headDim != 1) {
                throw new IllegalArgumentException("Mamba-1 has one channel per head");
            }
            if (version < 3 && (convWidth < 1 || mimoRank != 1)) {
                throw new IllegalArgumentException("Mamba-1 and Mamba-2 require a causal convolution and rank one");
            }
            if (version == 3 && (convWidth != 0 || stateSize < 4 || stateSize % 2 != 0)) {
                throw new IllegalArgumentException("Mamba-3 requires no convolution and an even state size of at least 4");
            }
        }
    }

    final Config config;

    /** Keeps custom configurations from earlier clients usable alongside the typed constructors. */
    public MambaLayer(Config config) {
        this.config = Objects.requireNonNull(config, "Mamba configuration");
    }

    MambaLayer(Config config, int version) {
        this(config);
        if (config.version != version) {
            throw new IllegalArgumentException("Expected a Mamba-" + version + " configuration");
        }
    }

    /** Selects the implementation for a custom configuration or a saved model. */
    public static MambaLayer of(Config config) {
        return switch (config.version) {
            case 1 -> new Mamba1(config);
            case 2 -> new Mamba2(config);
            case 3 -> new Mamba3(config);
            default -> throw new IllegalArgumentException("Unsupported Mamba version " + config.version);
        };
    }

    /** One diagonal state of length stateSize per expanded channel. */
    public static MambaLayer mamba1(int stateSize) {
        return new Mamba1(stateSize);
    }

    /** Each head shares a decay across headDim channels. headDim must divide twice the model width. */
    public static MambaLayer mamba2(int stateSize, int headDim) {
        return new Mamba2(stateSize, headDim);
    }

    /**
     * Use an even stateSize of at least four and a headDim that divides twice the model width.
     * Rank one selects SISO. Higher ranks mix multiple input and output streams through the same state.
     */
    public static MambaLayer mamba3(int stateSize, int headDim, int mimoRank) {
        return new Mamba3(stateSize, headDim, mimoRank);
    }

    public Config config() {
        return config;
    }

    @Override
    public List<Shape> inferOutputShapes(List<Shape> inputShapes) {
        requireInputCount(inputShapes.size(), 1, 1);
        Shape shape = inputShapes.getFirst();
        requireRank("input shape (without batch)", shape, 2, 2);
        if (shape.dim(0) < -1 || shape.dim(0) == 0 || shape.last() < 1) {
            throw new IllegalArgumentException("Expected positive [time, model] or [-1, model], got " + shape);
        }
        long inner = (long) shape.last() * config.expand;
        if (inner > Integer.MAX_VALUE || inner % config.headDim != 0) {
            throw new IllegalArgumentException("Expanded model width " + inner
                + " must fit in an int and be divisible by headDim " + config.headDim);
        }
        return inputShapes;
    }

    @Override
    public final void build(List<Shape> inputShapes) {
        int model = inferOutputShapes(inputShapes).getFirst().last();
        int inner = model * config.expand;
        int heads = inner / config.headDim;
        switch (config.version) {
            case 1 -> Mamba1.buildMixer(this, model, inner);
            case 2 -> Mamba2.buildMixer(this, model, inner, heads);
            case 3 -> Mamba3.buildMixer(this, model, inner, heads);
        }
    }

    // Check the largest matrices before allocating any weights. Tensor indices are ints.
    static void checkSize(long rows, long columns) {
        if (columns < 1 || columns > Integer.MAX_VALUE / rows) {
            throw new IllegalArgumentException("Mamba parameter exceeds the tensor size limit [" + rows + ", " + columns + "]");
        }
    }

    final void projections(int model, int inner, long projected) {
        checkSize(model, projected);
        int heads = inner / config.headDim;
        registerParam("in_proj", projectionWeights(model, (int) projected));
        registerParam("out_proj", projectionWeights(inner, model));
        registerParam("dt_bias", Tensors.zeros(heads));
        registerParam("D", Tensors.ones(heads));
    }

    final void convolution(int channels) {
        registerParam("conv_weight", Tensors.zeros(config.convWidth, channels));
        registerParam("conv_bias", Tensors.zeros(channels));
    }

    @Override
    public final void initWeights(List<Shape> inputShapes, RandomGenerator rng) {
        initProjection("in_proj", rng);
        initProjection("out_proj", rng);
        switch (config.version) {
            case 1 -> Mamba1.initMixer(this, rng);
            case 2 -> Mamba2.initMixer(this, rng);
        }

        // Invert softplus so the initial time steps are log-uniform in [0.001, 0.1].
        param("dt_bias").fill(() -> {
            double dt = Math.exp(rng.nextDouble(Math.log(0.001), Math.log(0.1)));
            return Math.log(Math.expm1(dt));
        });
    }

    final void initProjection(String name, RandomGenerator rng) {
        if (!(param(name) instanceof CpuTensor w)) {
            throw new IllegalStateException("Expected CPU projection " + name + " before initializing Mamba weights");
        }
        if (!(weightInit instanceof UniformXavierInit)) {
            generateWeights(name, rng, w.shapeAt(0), w.shapeAt(1));
            return;
        }
        // Match nn.Linear's fan-in bound while preserving Brain4J's packed projection layout.
        double bound = 1 / Math.sqrt(w.shapeAt(0));
        float[] data = w.matrixData();
        int[] strides = w.strides();
        for (int i = 0; i < w.shapeAt(0); i++) {
            for (int j = 0; j < w.shapeAt(1); j++) {
                data[i * strides[0] + j * strides[1]] = (float) rng.nextDouble(-bound, bound);
            }
        }
    }

    final void initConvolution(RandomGenerator rng) {
        double bound = 1 / Math.sqrt(config.convWidth);
        param("conv_weight").fill(() -> rng.nextDouble(-bound, bound));
        param("conv_bias").fill(() -> rng.nextDouble(-bound, bound));
    }

    @Override
    public final MambaLayer copy() {
        MambaLayer copy = getClass() == MambaLayer.class ? new MambaLayer(config) : of(config);
        copyParameters(copy);
        return copy;
    }

    @Override
    public final Tensor[] forward(StatesCache cache, Tensor... inputs) {
        requireInputCount(inputs.length, 1, 1);
        Tensor input = inputs[0];
        requireRank("input", input.shape(), 3, 3);
        if (param("in_proj") == null) {
            throw new IllegalStateException("Build the Mamba layer before calling forward");
        }
        Device device = input instanceof GpuTensor gpu ? gpu.device() : null;
        if (device == null ? !(input instanceof CpuTensor && param("in_proj") instanceof CpuTensor)
            : !(param("in_proj") instanceof GpuTensor w && w.device() == device)) {
            throw new IllegalArgumentException("Mamba input and weights must share a device. Move both with to(device).");
        }
        int batch = input.shapeAt(0);
        int time = input.shapeAt(1);
        int inner = param("out_proj").shapeAt(0);
        int heads = inner / config.headDim;
        if (batch < 1 || time < 1 || input.shapeAt(2) != param("in_proj").shapeAt(0)) {
            throw new IllegalArgumentException("Expected nonempty [batch, time, " + param("in_proj").shapeAt(0)
                + "], got " + input.shape());
        }

        MambaState state = cache != null && cache.isDecoding()
            ? cache.recurrentState(this, MambaState.class, batch, time, device, () -> initialState(device, batch, inner, heads))
            : null;
        Tensor projected = input.matmul(param("in_proj"));
        Tensor y = switch (config.version) {
            case 1 -> Mamba1.mix(this, projected, inner, state);
            case 2 -> Mamba2.mix(this, projected, inner, heads, state);
            case 3 -> Mamba3.mix(this, projected, inner, heads, state);
            default -> throw new IllegalStateException("Unsupported Mamba version " + config.version);
        };
        Tensor out = y.matmul(param("out_proj"));
        return tensors(state == null ? out : out.noGrad());
    }

    private MambaState initialState(Device device, int batch, int inner, int heads) {
        if (config.version == 3) {
            return MambaState.rotary(device, batch, inner, config.stateSize, heads);
        }
        int history = param("conv_weight").elements() - param("conv_bias").elements();
        return MambaState.convolution(device, batch, inner, config.stateSize, history, param("A_log"));
    }

    final Tensor convolve(Tensor x, MambaState state) {
        var conv = new MambaDepthwise(state);
        return conv.apply(x, param("conv_weight"), param("conv_bias")).activate(Activations.SWISH.function());
    }

    final Tensor timeStep(Tensor dt) {
        return dt.add(param("dt_bias")).activate(Activations.SOFTPLUS.function());
    }

    final Tensor decay(MambaState state) {
        Tensor a = param("A_log");
        // The GPU scan fuses the decay activation and its derivative.
        if (a instanceof GpuTensor) return a;
        return state == null ? a.map(v -> -Math.exp(v), v -> -Math.exp(v)) : state.decay();
    }

    final Tensor scan(MambaState state, Tensor x, Tensor z, Tensor bc, Tensor dt, Tensor a, Tensor lambda) {
        int batch = x.shapeAt(0), time = x.shapeAt(1), inner = x.shapeAt(2);
        int heads = inner / config.headDim;
        x = streams(x, heads, "mimo_x");
        z = streams(z, heads, "mimo_z");
        Tensor y = new MambaScan(config.version, state).apply(x, bc, dt, a, lambda);
        Tensor skip = param("D").reshape(heads, 1).broadcast(new int[] {heads, config.headDim});
        y = y.add(x.mul(skip)).mul(z.activate(Activations.SWISH.function()));
        if (config.mimoRank > 1) {
            y = y.mul(param("mimo_o")).sum(2, false);
        }
        return y.reshape(batch, time, inner);
    }

    private Tensor streams(Tensor x, int heads, String name) {
        int batch = x.shapeAt(0);
        int time = x.shapeAt(1);
        Tensor values = x.reshape(batch, time, 1, heads, config.headDim);
        if (config.mimoRank == 1) {
            return values;
        }
        return values.broadcast(new int[] {batch, time, config.mimoRank, heads, config.headDim}).mul(param(name));
    }

    static Tensor columns(Tensor x, int start, int width) {
        return x.slice(all(), all(), interval(start, start + width));
    }

    static Tensor norm(Tensor x, Tensor scale) {
        // Keep the learned scale outside the reduction so its gradient weights each channel separately.
        return x.div(x.mul(x).mean(-1, true).add(1e-5).sqrt()).mul(scale);
    }
}
