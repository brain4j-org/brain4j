package org.brain4j.math.operations.mamba;

import java.util.Arrays;
import java.util.stream.IntStream;

import org.silicon.api.device.ComputeBuffer;
import org.silicon.api.kernel.ComputeSize;

import org.brain4j.math.Tensors;
import org.brain4j.math.gpu.device.Device;
import org.brain4j.math.gpu.kernel.KernelFactory;
import org.brain4j.math.tensor.Tensor;
import org.brain4j.math.tensor.autograd.Operation;
import org.brain4j.math.tensor.impl.GpuTensor;

/**
 * Evaluates the state-space recurrence for a whole sequence in one autograd operation.
 *
 * @param version recurrence variant, from {@code 1} through {@code 3}
 * @param state mutable decoding state, or {@code null} to start from zero state for a full sequence
 */
public record MambaScan(int version, MambaState state) implements Operation {

    /**
     * Scans the projected tokens in causal order and reads the state through the C projection.
     * Records gradients for a full sequence when an operand tracks them.
     *
     * @param x input of shape {@code [batch, time, rank, heads, headDim]}, with rank one for versions 1 and 2
     * @param bc packed B then C. Shape {@code [batch, time, 2 * stateSize]} for versions 1 and 2,
     *     or {@code [batch, time, 2, rank, heads, stateSize]} for version 3
     * @param dt positive time steps of shape {@code [batch, time, heads]}
     * @param a decay rates on CPU or raw decay projections on GPU. Shape {@code [heads, stateSize]}
     *     for version 1, {@code [heads]} for version 2, or {@code [batch, time, heads]} for version 3
     * @param lambda version 3 mixing coefficients of shape {@code [batch, time, heads]},
     *     or {@code null} for versions 1 and 2
     * @return the scanned sequence with the same shape as {@code x}
     */
    public Tensor apply(Tensor x, Tensor bc, Tensor dt, Tensor a, Tensor lambda) {
        Tensor[] args = lambda == null ? new Tensor[] {bc, dt, a} : new Tensor[] {bc, dt, a, lambda};
        if (state == null && (x.usesGrad() || Arrays.stream(args).anyMatch(Tensor::usesGrad))) {
            return x.forward(this, args);
        }
        return lambda == null ? compute(x, bc, dt, a) : compute(x, bc, dt, a, lambda);
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public int requiredInputs() {
        return version == 3 ? 5 : 4;
    }

    /**
     * {@inheritDoc}
     * <p>Uses the first four arguments of {@link #apply(Tensor, Tensor, Tensor, Tensor, Tensor)}
     * for versions 1 and 2, and all five for version 3.
     */
    @Override
    public Tensor compute(Tensor... inputs) {
        if (inputs[0] instanceof GpuTensor) {
            return scanGpu(inputs, null)[0];
        }
        Tensor y = Tensors.zerosLike(inputs[0]);
        scan(inputs, y.data(), null);
        return y;
    }

    /**
     * {@inheritDoc}
     * <p>Gradients follow the order of the forward inputs.
     */
    @Override
    public Tensor[] backward(Tensor gradOutput, Tensor output, Tensor... inputs) {
        if (inputs[0] instanceof GpuTensor) return scanGpu(inputs, gradOutput);
        Tensor[] grads = Arrays.stream(inputs).map(Tensors::zerosLike).toArray(Tensor[]::new);
        scan(inputs, gradOutput.data(), grads);
        return grads;
    }

    private record Values(float[] x, float[] bc, float[] dt, float[] a, float[] lambda) {
        Values(Tensor[] tensors) {
            this(tensors[0].data(), tensors[1].data(), tensors[2].data(), tensors[3].data(),
                tensors.length == 5 ? tensors[4].data() : null);
        }
    }

    // X and Y are [batch, time, rank, inner]. Run a whole channel's state vector at once.
    // In v1 A is diagonal. In v2/v3 every coordinate in a head shares the same decay.
    private void scan(Tensor[] inputs, float[] y, Tensor[] grads) {
        int time = inputs[0].shapeAt(1);
        int heads = inputs[0].shapeAt(3);
        int p = inputs[0].shapeAt(4);
        int rank = inputs[0].shapeAt(2);
        int n = stateSize(inputs[1]);
        int lanes = inputs[0].shapeAt(0) * heads * p;
        Values u = new Values(inputs);
        float[] alpha = null;
        if (version != 1) {
            alpha = new float[u.dt.length];
            for (int i = 0; i < alpha.length; i++) {
                alpha[i] = (float) Math.exp(u.dt[i] * u.a[u.lambda == null ? i % heads : i]);
            }
        }
        var scan = new Sequence(time, heads, p, n, rank, u, alpha);
        if (grads != null) {
            scan.backward(lanes, y, new Values(grads));
            return;
        }

        int size = Math.multiplyExact(lanes, n);
        float[] ssm = state == null ? new float[size] : state.ssm;
        float[] last = u.lambda == null ? null : state == null ? new float[size] : state.previous;
        // Different channels write disjoint state and output. Keep short requests on the calling thread.

        if ((long) size * time >= 262144 && lanes >= 8) {
            IntStream.range(0, lanes)
                .parallel()
                .forEach(lane -> scan.forward(lane, ssm, last, y));
        } else {
            for (int lane = 0; lane < lanes; lane++) {
                scan.forward(lane, ssm, last, y);
            }
        }
    }

    private record Sequence(int time, int heads, int p, int n, int rank, Values u, float[] alpha) {
        // A null output requests recomputation for backward. The tape then holds all time steps
        // of just this channel. In inference the same n floats are updated in place at every step.
        void forward(int lane, float[] hidden, float[] drive, float[] y) {
            int inner = heads * p;
            int channel = lane % inner;
            int head = channel / p;
            int start = lane / inner * time;
            int stride = u.lambda == null ? n : heads * n;
            int column = u.lambda == null ? 0 : head * n;
            int before = y == null ? 0 : lane * n;

            for (int t = 0; t < time; t++) {
                int row = start + t;
                int i = row * heads + head;
                int xi = row * rank * inner + channel;
                int bi = row * 2 * rank * stride + column;
                int after = y == null ? before + n : before;
                float dt = u.dt[i];
                float x = u.x[xi];

                if (u.lambda == null) {
                    for (int j = 0; j < n; j++) {
                        float decay = alpha == null ? (float) Math.exp(dt * u.a[head * n + j]) : alpha[i];
                        float s = decay * hidden[before + j] + dt * (u.bc[bi + j] * x);
                        hidden[after + j] = s;
                    }
                } else {
                    // Mamba-3 Eq. 5. The left endpoint decays with the old state.
                    float left = (1 - u.lambda[i]) * dt;
                    float right = u.lambda[i] * dt;
                    for (int j = 0; j < n; j++) {
                        hidden[after + j] = alpha[i] * (hidden[before + j] + left * drive[before + j]);
                        drive[after + j] = u.bc[bi + j] * x;
                    }
                    // Keep the state dimension contiguous even when the projection has several ranks.
                    for (int r = 1; r < rank; r++) {
                        int base = bi + r * stride;
                        float value = u.x[xi + r * inner];
                        for (int j = 0; j < n; j++) {
                            drive[after + j] += u.bc[base + j] * value;
                        }
                    }
                    for (int j = 0; j < n; j++) {
                        hidden[after + j] += right * drive[after + j];
                    }
                }
                if (y != null) {
                    for (int r = 0; r < rank; r++) {
                        int ci = bi + (rank + r) * stride;
                        float out = 0;
                        for (int j = 0; j < n; j++) {
                            out += u.bc[ci + j] * hidden[after + j];
                        }
                        y[xi + r * inner] = out;
                    }
                }
                before = after;
            }
        }

        void backward(int lanes, float[] dy, Values g) {
            int inner = heads * p;
            boolean trap = u.lambda != null;
            int stride = trap ? heads * n : n;
            float[] hidden = new float[Math.multiplyExact(time + 1, n)];
            float[] drive = trap ? new float[hidden.length] : null;
            float[] ds = new float[n], carry = new float[n], dv = new float[n];

            // The first row stays zero. Reuse the scratch space across all channels and batches.
            for (int lane = 0; lane < lanes; lane++) {
                forward(lane, hidden, drive, null);
                Arrays.fill(ds, 0);
                Arrays.fill(carry, 0);
                int channel = lane % inner;
                int head = channel / p;
                int start = lane / inner * time;

                for (int t = time - 1; t >= 0; t--) {
                    int row = start + t;
                    int i = row * heads + head;
                    int xi = row * rank * inner + channel;
                    int bi = row * 2 * rank * stride + (trap ? head * n : 0);
                    float dt = u.dt[i];
                    float mix = trap ? u.lambda[i] : 1;

                    for (int r = 0; r < rank; r++) {
                        int ci = bi + (rank + r) * stride;
                        float go = dy[xi + r * inner];
                        for (int j = 0; j < n; j++) {
                            ds[j] += go * u.bc[ci + j];
                            g.bc[ci + j] += go * hidden[(t + 1) * n + j];
                        }
                    }

                    float dTime = 0, dA = 0, dMix = 0;
                    for (int j = 0; j < n; j++) {
                        int prev = t * n + j;
                        int ai = alpha == null ? head * n + j : trap ? i : head;
                        float decay = alpha == null ? (float) Math.exp(dt * u.a[ai]) : alpha[i];
                        float last = trap ? drive[prev] : 0;
                        float v = trap ? drive[prev + n] : u.x[xi] * u.bc[bi + j];
                        float grad = ds[j];
                        float dLogAlpha = grad * decay * (hidden[prev] + (1 - mix) * dt * last);
                        if (alpha == null) g.a[ai] += dLogAlpha * dt;
                        else dA += dLogAlpha * dt;
                        dTime += dLogAlpha * u.a[ai] + grad * (mix * v + (1 - mix) * decay * last);
                        dMix += grad * dt * (v - decay * last);

                        // Each drive contributes to this step and the next one.
                        dv[j] = carry[j] + grad * mix * dt;
                        carry[j] = grad * (1 - mix) * dt * decay;
                        ds[j] = grad * decay;
                    }

                    for (int r = 0; r < rank; r++) {
                        int base = bi + r * stride;
                        float x = u.x[xi + r * inner], dx = 0;
                        for (int j = 0; j < n; j++) {
                            dx += dv[j] * u.bc[base + j];
                            g.bc[base + j] += dv[j] * x;
                        }
                        g.x[xi + r * inner] = dx;
                    }

                    g.dt[i] += dTime;
                    if (alpha != null) g.a[trap ? i : head] += dA;
                    if (trap) g.lambda[i] += dMix;
                }
            }
        }
    }

    private int stateSize(Tensor bc) {
        return version == 3 ? bc.shapeAt(5) : bc.shapeAt(2) / 2;
    }

    private static ComputeBuffer data(Tensor tensor) {
        return ((GpuTensor) tensor).dataBuffer();
    }

    private Tensor[] scanGpu(Tensor[] inputs, Tensor dy) {
        GpuTensor x = (GpuTensor) inputs[0];
        Device device = x.device();

        int batch = x.shapeAt(0);
        int time = x.shapeAt(1);
        int rank = x.shapeAt(2);
        int heads = x.shapeAt(3);
        int p = x.shapeAt(4), inner = heads * p;
        int n = stateSize(inputs[1]);
        int lanes = Math.multiplyExact(batch, inner);

        boolean backward = dy != null;
        int rows = backward ? Math.addExact(Math.multiplyExact(2, time), 1) : version == 3 ? 2 : 1;
        int size = Math.multiplyExact(Math.multiplyExact(lanes, n), rows);

        ComputeBuffer memory = state != null ? state.memory : data(GpuTensor.empty(device, size));
        GpuTensor result = GpuTensor.empty(device, x.shape().dims());
        GpuTensor dt = backward ? GpuTensor.empty(device, batch, time, heads, p) : result;
        GpuTensor da = !backward ? result : version == 1
            ? GpuTensor.empty(device, batch, inner, n) : GpuTensor.empty(device, batch, time, heads, p);
        GpuTensor dm = backward && version == 3 ? GpuTensor.empty(device, batch, time, heads, p) : result;

        KernelFactory.create(device, "mamba_scan")
            .buffer(data(x))
            .buffer(data(inputs[1]))
            .buffer(data(inputs[2]))
            .buffer(data(inputs[3]))
            .buffer(data(version == 3 ? inputs[4] : inputs[2]))
            .buffer(data(backward ? dy : x))
            .buffer(memory)
            .buffer(data(result))
            .buffer(data(dt))
            .buffer(data(da))
            .buffer(data(dm))
            .intVal(version)
            .intVal(time)
            .intVal(heads)
            .intVal(p)
            .intVal(n)
            .intVal(rank)
            .intVal(state == null ? -1 : state.prefix)
            .intVal(backward ? 1 : 0)
            .launch(device.queue(), new ComputeSize(Math.multiplyExact(lanes, 32), 1, 1), new ComputeSize(32, 1, 1));
        if (!backward) return new Tensor[] {result};

        // Reduce the gradients of shared parameters after the scan, without floating-point atomics.
        GpuTensor dbc = GpuTensor.empty(device, inputs[1].shape().dims());
        KernelFactory.create(device, "mamba_bc")
            .buffer(data(x))
            .buffer(data(dy))
            .buffer(memory)
            .buffer(data(dbc))
            .intVal(dbc.size() / 2)
            .intVal(time)
            .intVal(inner)
            .intVal(version == 3 ? p : inner)
            .intVal(n)
            .intVal(rank)
            .launch(device.queue(), new ComputeSize(dbc.size() / 2, 1, 1), new ComputeSize(256, 1, 1));

        Tensor dTime = dt.sum(3, false);
        Tensor dA = version == 1 ? da.sum(0, false) : da.sum(3, false);

        if (version == 2) {
            dA = dA.reshape(batch * time, heads).sum(0, false);
        }

        return version == 3 ? new Tensor[] {result, dbc, dTime, dA, dm.sum(3, false)}
            : new Tensor[] {result, dbc, dTime, dA};
    }
}
