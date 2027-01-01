package org.brain4j.core.layer.impl;

import java.util.Arrays;
import java.util.stream.IntStream;

import org.brain4j.math.Tensors;
import org.brain4j.math.operations.mamba.GpuMamba;
import org.brain4j.math.tensor.Tensor;
import org.brain4j.math.tensor.autograd.Operation;
import org.brain4j.math.tensor.impl.GpuTensor;

/** One operation for the sequence so the autograd graph has constant depth in the context length. */
record MambaScan(MambaLayer.Config config, MambaLayer.State state) implements Operation {

    Tensor apply(Tensor x, Tensor bc, Tensor dt, Tensor a, Tensor lambda) {
        Tensor[] args = lambda == null ? new Tensor[] {bc, dt, a} : new Tensor[] {bc, dt, a, lambda};
        if (state == null && (x.usesGrad() || Arrays.stream(args).anyMatch(Tensor::usesGrad))) {
            return x.forward(this, args);
        }
        return lambda == null ? compute(x, bc, dt, a) : compute(x, bc, dt, a, lambda);
    }

    @Override
    public int requiredInputs() {
        return config.version() == 3 ? 5 : 4;
    }

    @Override
    public Tensor compute(Tensor... inputs) {
        if (inputs[0] instanceof GpuTensor) {
            return GpuMamba.scan(config.version(), inputs, state == null ? null : state.gpu(), null)[0];
        }
        Tensor y = Tensors.zerosLike(inputs[0]);
        scan(inputs, y.data(), null);
        return y;
    }

    @Override
    public Tensor[] backward(Tensor gradOutput, Tensor output, Tensor... inputs) {
        if (inputs[0] instanceof GpuTensor) return GpuMamba.scan(config.version(), inputs, null, gradOutput);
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
        int lanes = inputs[0].shapeAt(0) * heads * config.headDim();
        Values u = new Values(inputs);
        float[] alpha = null;
        if (config.version() != 1) {
            alpha = new float[u.dt.length];
            for (int i = 0; i < alpha.length; i++) {
                alpha[i] = (float) Math.exp(u.dt[i] * u.a[u.lambda == null ? i % heads : i]);
            }
        }
        var scan = new Sequence(time, heads, config.headDim(), config.stateSize(), config.mimoRank(), u, alpha);
        if (grads != null) {
            scan.backward(lanes, y, new Values(grads));
            return;
        }

        int size = Math.multiplyExact(lanes, config.stateSize());
        float[] ssm = state == null ? new float[size] : state.ssm();
        float[] last = u.lambda == null ? null : state == null ? new float[size] : state.previous();
        // Different channels write disjoint state and output. Keep short requests on the calling thread.
        if ((long) size * time >= 262144 && lanes >= 8) {
            IntStream.range(0, lanes).parallel().forEach(lane -> scan.forward(lane, ssm, last, y));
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

    static Tensor rotate(Tensor bc, Tensor increments, MambaLayer.State state) {
        Rotary rotary = new Rotary(state);
        return state == null && (bc.usesGrad() || increments.usesGrad())
            ? bc.forward(rotary, increments) : rotary.compute(bc, increments);
    }

    // B and C share the same accumulated phase. SISO pairs adjacent coordinates and MIMO
    // pairs the two halves, matching the two upstream kernel layouts.
    private record Rotary(MambaLayer.State state) implements Operation {

        @Override
        public Tensor compute(Tensor... inputs) {
            if (inputs[0] instanceof GpuTensor) {
                return GpuMamba.rotate(inputs, state == null ? null : state.gpu(), null, null)[0];
            }
            Tensor result = inputs[0].copy();
            rotatePairs(result, inputs[1], null, null);
            return result;
        }

        @Override
        public Tensor[] backward(Tensor gradOutput, Tensor output, Tensor... inputs) {
            if (inputs[0] instanceof GpuTensor) return GpuMamba.rotate(inputs, null, gradOutput, output);
            Tensor grad = gradOutput.copy();
            Tensor dPhase = Tensors.zerosLike(inputs[1]);
            rotatePairs(grad, inputs[1], output.data(), dPhase.data());
            return new Tensor[] {grad, dPhase};
        }

        private void rotatePairs(Tensor values, Tensor increments, float[] output, float[] dPhase) {
            double[] phase = state == null ? null : state.phase();
            int batch = values.shapeAt(0);
            int time = values.shapeAt(1);
            int rank = values.shapeAt(3);
            int heads = values.shapeAt(4);
            int n = values.shapeAt(5);
            int pairs = n / 4;
            float[] x = values.data();
            float[] delta = increments.data();
            for (int b = 0; b < batch; b++) {
                for (int h = 0; h < heads; h++) {
                    for (int j = 0; j < pairs; j++) {
                        int pos = (b * heads + h) * pairs + j;
                        // A float prefix loses small increments at long offsets. Keep the running angle in double.
                        double angle = phase == null ? 0 : phase[pos];
                        for (int t = 0; t < time; t++) {
                            int row = b * time + t;
                            int i = (row * heads + h) * pairs + j;
                            angle += delta[i];
                            float cos = (float) Math.cos(angle);
                            float sin = (float) Math.sin(angle);
                            for (int r = 0; r < 2 * rank; r++) {
                                int base = ((row * 2 * rank + r) * heads + h) * n;
                                int u = base + (rank == 1 ? 2 * j : j);
                                int v = u + (rank == 1 ? 1 : n / 2);
                                if (dPhase != null) {
                                    dPhase[i] += x[v] * output[u] - x[u] * output[v];
                                }
                                float s = dPhase == null ? sin : -sin;
                                float left = x[u];
                                x[u] = cos * left - s * x[v];
                                x[v] = s * left + cos * x[v];
                            }
                        }
                        if (phase != null) {
                            phase[pos] = angle;
                        }
                        // The adjoint of a prefix sum is a suffix sum.
                        if (dPhase != null) {
                            for (int t = time - 2; t >= 0; t--) {
                                int i = ((b * time + t) * heads + h) * pairs + j;
                                dPhase[i] += dPhase[i + heads * pairs];
                            }
                        }
                    }
                }
            }
        }
    }
}
