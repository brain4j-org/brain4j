package org.brain4j.core.layer.impl;

import java.util.List;
import java.util.Objects;
import java.util.random.RandomGenerator;

import org.brain4j.core.layer.Layer;
import org.brain4j.math.Tensors;
import org.brain4j.math.activation.Activations;
import org.brain4j.math.data.StatesCache;
import org.brain4j.math.gpu.device.Device;
import org.brain4j.math.operations.mamba.GpuMamba;
import org.brain4j.math.tensor.Shape;
import org.brain4j.math.tensor.Tensor;
import org.brain4j.math.tensor.autograd.Operation;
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
public final class MambaLayer extends Layer {

    private static final double MIN_DECAY = 1e-4;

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

    private final Config config;

    public MambaLayer(Config config) {
        this.config = Objects.requireNonNull(config, "Mamba configuration");
    }

    /** One diagonal state of length stateSize per expanded channel. */
    public static MambaLayer mamba1(int stateSize) {
        return new MambaLayer(new Config(1, stateSize, 2, 1, 4, 1));
    }

    /** Each head shares a decay across headDim channels. headDim must divide twice the model width. */
    public static MambaLayer mamba2(int stateSize, int headDim) {
        return new MambaLayer(new Config(2, stateSize, 2, headDim, 4, 1));
    }

    /**
     * Use an even stateSize of at least four and a headDim that divides twice the model width.
     * Rank one selects SISO. Higher ranks mix multiple input and output streams through the same state.
     */
    public static MambaLayer mamba3(int stateSize, int headDim, int mimoRank) {
        return new MambaLayer(new Config(3, stateSize, 2, headDim, 0, mimoRank));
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

    // --------------- Parameter layout and initialization -----------------

    @Override
    public void build(List<Shape> inputShapes) {
        int model = inferOutputShapes(inputShapes).getFirst().last();
        int inner = model * config.expand;
        int heads = inner / config.headDim;
        int n = config.stateSize;
        int rank = config.mimoRank;

        // Projection order follows state-spaces/mamba. Only v1 computes dt, B and C after the convolution.
        long projected = switch (config.version) {
            case 1 -> 2L * inner;                                      // x, z
            case 2 -> 2L * inner + 2L * n + heads;                     // z, x, B, C, dt
            default -> 2L * inner + 2L * rank * n + 3L * heads + n / 4; // z, x, B, C, dt, A, lambda, angles
        };
        // Check the largest weights before allocating any of them. Brain4J indexes tensors with ints.
        long channels = config.version == 1 ? inner : inner + 2L * n;
        if (projected < 1 || projected > Integer.MAX_VALUE / model
            || channels * config.convWidth > Integer.MAX_VALUE
            || (config.version == 1 && 2L * n + Math.ceilDiv(model, 16) > Integer.MAX_VALUE / inner)
            || (config.version == 3 && 2L * rank * n > Integer.MAX_VALUE / heads)) {
            throw new IllegalArgumentException("Mamba parameter exceeds the tensor size limit for width " + model + " and " + config);
        }
        registerParam("in_proj", projectionWeights(model, (int) projected));
        registerParam("out_proj", projectionWeights(inner, model));
        registerParam("dt_bias", Tensors.zeros(heads));
        registerParam("D", Tensors.ones(heads));

        if (config.version < 3) {
            registerParam("conv_weight", Tensors.zeros(config.convWidth, (int) channels));
            registerParam("conv_bias", Tensors.zeros((int) channels));
        }
        if (config.version == 1) {
            int dtRank = Math.ceilDiv(model, 16);
            registerParam("x_proj", projectionWeights(inner, dtRank + 2 * n));
            registerParam("dt_proj", Tensors.zeros(dtRank, inner));
            registerParam("A_log", Tensors.zeros(inner, n));
        } else if (config.version == 2) {
            registerParam("A_log", Tensors.zeros(heads));
            registerParam("norm", Tensors.ones(inner));
        } else {
            registerParam("bc_norm", Tensors.ones(2, 1, n));
            registerParam("bc_bias", Tensors.ones(2, rank, heads, n));
            if (rank > 1) {
                registerParam("mimo_x", Tensors.zeros(rank, heads, config.headDim).fill(1f / rank));
                registerParam("mimo_z", Tensors.ones(rank, heads, config.headDim));
                registerParam("mimo_o", Tensors.zeros(rank, heads, config.headDim).fill(1f / rank));
            }
        }
    }

    @Override
    public void initWeights(List<Shape> inputShapes, RandomGenerator rng) {
        for (String name : List.of("in_proj", "out_proj", "x_proj")) {
            if (param(name) == null) {
                continue;
            }
            CpuTensor w = (CpuTensor) param(name);
            if (!(weightInit instanceof UniformXavierInit)) {
                generateWeights(name, rng, w.shapeAt(0), w.shapeAt(1));
                continue;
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
        if (config.version < 3) {
            double bound = 1 / Math.sqrt(config.convWidth);
            param("conv_weight").fill(() -> rng.nextDouble(-bound, bound));
            param("conv_bias").fill(() -> rng.nextDouble(-bound, bound));
        }
        if (config.version == 1) {
            double bound = 1 / Math.sqrt(param("dt_proj").shapeAt(0));
            param("dt_proj").fill(() -> rng.nextDouble(-bound, bound));
            float[] a = param("A_log").data();
            for (int i = 0; i < a.length; i++) {
                a[i] = (float) Math.log(1 + i % config.stateSize);
            }
        } else if (config.version == 2) {
            param("A_log").fill(() -> Math.log(rng.nextDouble(1, 16)));
        }

        // Invert softplus so the initial time steps are log-uniform in [0.001, 0.1].
        param("dt_bias").fill(() -> {
            double dt = Math.exp(rng.nextDouble(Math.log(0.001), Math.log(0.1)));
            return Math.log(Math.expm1(dt));
        });
    }

    @Override
    public MambaLayer copy() {
        MambaLayer copy = new MambaLayer(config);
        copyParameters(copy);
        return copy;
    }

    // --------------- Projections, selective scan and output gate -----------------

    @Override
    public Tensor[] forward(StatesCache cache, Tensor... inputs) {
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
        int n = config.stateSize;
        int rank = config.mimoRank;
        if (batch < 1 || time < 1 || input.shapeAt(2) != param("in_proj").shapeAt(0)) {
            throw new IllegalArgumentException("Expected nonempty [batch, time, " + param("in_proj").shapeAt(0)
                + "], got " + input.shape());
        }

        State state = cache != null && cache.isDecoding()
            ? cache.recurrentState(this, State.class, batch, time, device, () -> initialState(device, batch, inner, heads))
            : null;

        Tensor projected = input.matmul(param("in_proj"));
        Tensor x, z, bc, dt, a;
        Tensor lambda = null;

        if (config.version == 1) {
            x = convolve(columns(projected, 0, inner), state);
            z = columns(projected, inner, inner);
            Tensor params = x.matmul(param("x_proj"));
            int dtRank = param("dt_proj").shapeAt(0);
            dt = columns(params, 0, dtRank).matmul(param("dt_proj"));
            bc = columns(params, dtRank, 2 * n);
        } else {
            z = columns(projected, 0, inner);
            Tensor xbc = columns(projected, inner, inner + 2 * rank * n);
            if (config.version == 2) {
                xbc = convolve(xbc, state);
            }
            x = columns(xbc, 0, inner);
            bc = columns(xbc, inner, 2 * rank * n);
            dt = columns(projected, 2 * inner + 2 * rank * n, heads);
        }
        dt = dt.add(param("dt_bias")).activate(Activations.SOFTPLUS.function());

        if (config.version == 3) {
            int offset = 2 * inner + 2 * rank * n + heads;
            // The official v3 decay uses a positive heavy-tailed activation, floored at 1e-4.
            a = columns(projected, offset, heads);
            if (device == null) {
                a = a.map(
                    v -> v >= 0 ? -1 - v : -Math.max(MIN_DECAY, 1 / (1 - v)),
                    v -> v >= 0 ? -1 : 1 / (1 - v) < MIN_DECAY ? 0 : -1 / ((1 - v) * (1 - v)));
            }
            lambda = columns(projected, offset + heads, heads).activate(Activations.SIGMOID.function());
            Tensor angles = columns(projected, offset + 2 * heads, n / 4);
            bc = norm(bc.reshape(batch * time, 2, rank, n), param("bc_norm").broadcast(new int[] {2, rank, n}))
                .reshape(batch, time, 2, rank, 1, n)
                .broadcast(new int[] {batch, time, 2, rank, heads, n}).add(param("bc_bias"));
            Tensor increments = angles.activate(Activations.TANH.function()).mul(Math.PI)
                .reshape(batch, time, 1, n / 4).broadcast(new int[] {batch, time, heads, n / 4})
                .mul(dt.reshape(batch, time, heads, 1));
            bc = MambaScan.rotate(bc, increments, state);
        } else if (device != null) {
            // The device scan fuses the decay activation and its derivative for all three versions.
            a = param("A_log");
        } else {
            a = state == null ? param("A_log").map(v -> -Math.exp(v), v -> -Math.exp(v)) : state.a;
        }

        // X and Z are [batch, time, rank, heads, headDim]. All ranks write to the same [headDim, n] state.
        x = streams(x, heads, "mimo_x");
        z = streams(z, heads, "mimo_z");
        Tensor y = new MambaScan(config, state).apply(x, bc, dt, a, lambda);
        // Expand just the per-head scale. Repeating its contiguous rows avoids indexing every element.
        Tensor skip = param("D").reshape(heads, 1).broadcast(new int[] {heads, config.headDim});
        y = y.add(x.mul(skip)).mul(z.activate(Activations.SWISH.function()));
        if (rank > 1) {
            y = y.mul(param("mimo_o")).sum(2, false);
        }
        y = y.reshape(batch, time, inner);
        if (config.version == 2) {
            y = norm(y, param("norm"));
        }
        Tensor out = y.matmul(param("out_proj"));
        return tensors(state == null ? out : out.noGrad());
    }

    record State(float[] ssm, float[] previous, double[] phase, float[] history, Tensor a, GpuMamba gpu)
        implements AutoCloseable {
        @Override
        public void close() {
            if (gpu != null) gpu.close();
        }
    }

    private State initialState(Device device, int batch, int inner, int heads) {
        int size = Math.multiplyExact(Math.multiplyExact(batch, inner), config.stateSize);
        if (device != null) {
            int prefix = config.version == 3 ? heads * (config.stateSize / 4)
                : param("conv_weight").elements() - param("conv_bias").elements();
            var gpu = new GpuMamba(device, Math.multiplyExact(batch, prefix),
                config.version == 3 ? Math.multiplyExact(2, size) : size);
            return new State(null, null, null, null, null, gpu);
        }
        float[] ssm = new float[size];
        if (config.version == 3) {
            return new State(ssm, new float[ssm.length], new double[batch * heads * (config.stateSize / 4)], null, null, null);
        }
        // The learned generator is constant throughout a decoding session.
        Tensor a = param("A_log").copy().mapHere(v -> -Math.exp(v));
        float[] history = config.convWidth == 1 ? null
            : new float[Math.multiplyExact(batch, param("conv_weight").elements() - param("conv_bias").elements())];
        return new State(ssm, null, null, history, a, null);
    }

    private Tensor convolve(Tensor x, State state) {
        Tensor w = param("conv_weight");
        Tensor bias = param("conv_bias");
        var conv = new Depthwise(state);
        Tensor y = state == null && (x.usesGrad() || w.usesGrad() || bias.usesGrad())
            ? x.forward(conv, w, bias) : conv.compute(x, w, bias);
        return y.activate(Activations.SWISH.function());
    }

    // One contiguous pass over channels per tap. The last tap sees the current token.
    private record Depthwise(State state) implements Operation {
        @Override
        public int requiredInputs() {
            return 3;
        }

        @Override
        public Tensor compute(Tensor... inputs) {
            if (inputs[0] instanceof GpuTensor) {
                return GpuMamba.convolve(inputs, state == null ? null : state.gpu, null)[0];
            }
            Tensor out = Tensors.zerosLike(inputs[0]);
            apply(inputs, out.data(), null);
            return out;
        }

        @Override
        public Tensor[] backward(Tensor gradOutput, Tensor output, Tensor... inputs) {
            if (inputs[0] instanceof GpuTensor) return GpuMamba.convolve(inputs, null, gradOutput);
            Tensor[] grads = {Tensors.zerosLike(inputs[0]), Tensors.zerosLike(inputs[1]), Tensors.zerosLike(inputs[2])};
            apply(inputs, gradOutput.data(), grads);
            return grads;
        }

        private void apply(Tensor[] inputs, float[] y, Tensor[] grads) {
            float[] history = state == null ? null : state.history;
            float[] x = inputs[0].data(), w = inputs[1].data(), bias = inputs[2].data();
            float[] dx = grads == null ? null : grads[0].data();
            float[] dw = grads == null ? null : grads[1].data();
            float[] db = grads == null ? null : grads[2].data();
            int width = inputs[1].shapeAt(0);
            int time = inputs[0].shapeAt(1);
            int dim = bias.length;
            int past = (width - 1) * dim;
            for (int b = 0; b < inputs[0].shapeAt(0); b++) {
                for (int t = 0; t < time; t++) {
                    int dst = (b * time + t) * dim;
                    for (int k = history == null ? Math.max(0, width - 1 - t) : 0; k < width; k++) {
                        int offset = (t + k - width + 1) * dim;
                        int src = offset < 0 ? (b + 1) * past + offset : b * time * dim + offset;
                        float[] values = offset < 0 ? history : x;
                        int tap = k * dim;
                        if (grads == null) {
                            for (int c = 0; c < dim; c++) {
                                y[dst + c] += values[src + c] * w[tap + c];
                            }
                        } else {
                            for (int c = 0; c < dim; c++) {
                                dx[src + c] += y[dst + c] * w[tap + c];
                                dw[tap + c] += y[dst + c] * x[src + c];
                            }
                        }
                    }
                    for (int c = 0; c < dim; c++) {
                        if (grads == null) y[dst + c] += bias[c];
                        else db[c] += y[dst + c];
                    }
                }
                if (history != null) {
                    // A short chunk leaves some of the old prefix in the cache.
                    int keep = Math.max(0, past - time * dim);
                    System.arraycopy(history, b * past + past - keep, history, b * past, keep);
                    System.arraycopy(x, (b + 1) * time * dim - (past - keep), history, b * past + keep, past - keep);
                }
            }
        }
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

    private static Tensor columns(Tensor x, int start, int width) {
        return x.slice(all(), all(), interval(start, start + width));
    }

    private static Tensor norm(Tensor x, Tensor scale) {
        // Keep the learned scale outside the reduction so its gradient weights each channel separately.
        return x.div(x.mul(x).mean(-1, true).add(1e-5).sqrt()).mul(scale);
    }
}
