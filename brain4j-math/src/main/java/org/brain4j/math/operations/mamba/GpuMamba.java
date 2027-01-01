package org.brain4j.math.operations.mamba;

import org.silicon.api.SiliconException;
import org.silicon.api.backend.BackendType;
import org.silicon.api.device.ComputeBuffer;
import org.silicon.api.kernel.ComputeSize;
import org.silicon.api.slang.SlangCompiler;

import org.brain4j.math.Tensors;
import org.brain4j.math.gpu.GpuContext;
import org.brain4j.math.gpu.device.Device;
import org.brain4j.math.gpu.kernel.KernelFactory;
import org.brain4j.math.tensor.Tensor;
import org.brain4j.math.tensor.impl.GpuTensor;

/** Device kernels shared by all three mixers. Only incremental inference needs persistent storage. */
public final class GpuMamba implements AutoCloseable {
    private final Device device;
    private final ComputeBuffer memory;
    private final int prefix;

    public GpuMamba(Device device, int prefix, int stateSize) {
        this.device = device;
        this.prefix = prefix;
        // Convolution history or rotary phase, followed by the state and (in v3) the previous drive.
        memory = device.createBuffer(new float[Math.addExact(prefix, stateSize)]);
    }

    @Override
    public void close() {
        if (!memory.alive()) return;
        try {
            device.queue().await();
            memory.free();
        } catch (SiliconException e) {
            throw new IllegalStateException("Failed to release Mamba state", e);
        }
    }

    private static KernelFactory kernel(Device device, String name) {
        // Keep Mamba compilation out of device startup for other models.
        synchronized (device) {
            if (GpuContext.getModule(device, name) == null) {
                String root = device.context().backendType() == BackendType.METAL ? "shaders/metal/" : "shaders/";
                try {
                    var module = new SlangCompiler(device.context()).compileFromResource(root + "mamba/" + name + ".slang");
                    GpuContext.register(device, name, module);
                    GpuContext.storeModule(device, name, module);
                } catch (SiliconException e) {
                    throw new IllegalStateException("Failed to compile " + name, e);
                }
            }
        }
        return KernelFactory.create(device, name);
    }

    private static ComputeBuffer data(Tensor tensor) {
        return ((GpuTensor) tensor).dataBuffer();
    }

    // These buffers are fully overwritten, including when recycled from an earlier batch.
    private static GpuTensor empty(Device device, int... shape) {
        return new GpuTensor(device, shape, Tensors.computeStrides(shape));
    }

    private static void launch(Device device, KernelFactory kernel, int count, int width) {
        kernel.launch(device.queue(), new ComputeSize(count, 1, 1), new ComputeSize(width, 1, 1));
    }

    public static Tensor[] convolve(Tensor[] inputs, GpuMamba cache, Tensor dy) {
        GpuTensor x = (GpuTensor) inputs[0];
        Device device = x.device();
        int batch = x.shapeAt(0), time = x.shapeAt(1), dim = x.shapeAt(2), width = inputs[1].shapeAt(0);
        GpuTensor result = empty(device, batch, time, dim);
        GpuTensor dw = dy == null ? result : empty(device, width, dim);
        GpuTensor db = dy == null ? result : empty(device, dim);
        var op = kernel(device, "mamba_conv")
            .buffer(data(x)).buffer(data(inputs[1])).buffer(data(inputs[2])).buffer(data(dy == null ? x : dy))
            .buffer(data(result)).buffer(cache == null ? data(result) : cache.memory).buffer(data(dw)).buffer(data(db))
            .intVal(batch).intVal(time).intVal(dim).intVal(width).intVal(dy != null ? 2 : cache != null ? 1 : 0);
        int count = cache != null ? batch * dim : dy == null ? x.size() : Math.max(x.size(), dw.size());
        launch(device, op, count, 256);
        return dy == null ? new Tensor[] {result} : new Tensor[] {result, dw, db};
    }

    public static Tensor[] rotate(Tensor[] inputs, GpuMamba cache, Tensor dy, Tensor output) {
        GpuTensor values = (GpuTensor) (dy == null ? inputs[0] : dy).copy();
        Device device = values.device();
        int batch = values.shapeAt(0), time = values.shapeAt(1), rank = values.shapeAt(3);
        int heads = values.shapeAt(4), n = values.shapeAt(5);
        GpuTensor grad = dy == null ? values : empty(device, batch, time, heads, n / 4);
        var op = kernel(device, "mamba_rotary")
            .buffer(data(values)).buffer(data(inputs[1])).buffer(data(output == null ? inputs[0] : output))
            .buffer(data(grad)).buffer(cache == null ? data(values) : cache.memory)
            .intVal(batch).intVal(time).intVal(heads).intVal(n).intVal(rank)
            .intVal(dy != null ? 2 : cache != null ? 1 : 0);
        launch(device, op, inputs[1].elements() / time, 256);
        return dy == null ? new Tensor[] {values} : new Tensor[] {values, grad};
    }

    public static Tensor[] scan(int version, Tensor[] inputs, GpuMamba cache, Tensor dy) {
        GpuTensor x = (GpuTensor) inputs[0];
        Device device = x.device();
        int batch = x.shapeAt(0), time = x.shapeAt(1), rank = x.shapeAt(2);
        int heads = x.shapeAt(3), p = x.shapeAt(4), inner = heads * p;
        int n = version == 3 ? inputs[1].shapeAt(5) : inputs[1].shapeAt(2) / 2;
        int lanes = Math.multiplyExact(batch, inner);
        boolean backward = dy != null;
        int rows = backward ? Math.addExact(Math.multiplyExact(2, time), 1) : version == 3 ? 2 : 1;
        int size = Math.multiplyExact(Math.multiplyExact(lanes, n), rows);
        ComputeBuffer memory = cache != null ? cache.memory : data(empty(device, size));
        GpuTensor result = empty(device, x.shape().dims());
        GpuTensor dt = backward ? empty(device, batch, time, heads, p) : result;
        GpuTensor da = !backward ? result : version == 1
            ? empty(device, batch, inner, n) : empty(device, batch, time, heads, p);
        GpuTensor dm = backward && version == 3 ? empty(device, batch, time, heads, p) : result;

        var op = kernel(device, "mamba_scan")
            .buffer(data(x)).buffer(data(inputs[1])).buffer(data(inputs[2])).buffer(data(inputs[3]))
            .buffer(data(version == 3 ? inputs[4] : inputs[2])).buffer(data(backward ? dy : x))
            .buffer(memory).buffer(data(result)).buffer(data(dt)).buffer(data(da)).buffer(data(dm))
            .intVal(version).intVal(time).intVal(heads).intVal(p).intVal(n).intVal(rank)
            .intVal(cache == null ? -1 : cache.prefix).intVal(backward ? 1 : 0);
        launch(device, op, Math.multiplyExact(lanes, 32), 32);
        if (!backward) return new Tensor[] {result};

        // Reduce the gradients of shared parameters after the scan, without floating-point atomics.
        GpuTensor dbc = empty(device, inputs[1].shape().dims());
        var reduce = kernel(device, "mamba_bc")
            .buffer(data(x)).buffer(data(dy)).buffer(memory).buffer(data(dbc))
            .intVal(dbc.size() / 2).intVal(time).intVal(inner).intVal(version == 3 ? p : inner).intVal(n).intVal(rank);
        launch(device, reduce, dbc.size() / 2, 256);
        Tensor dTime = dt.sum(3, false);
        Tensor dA = version == 1 ? da.sum(0, false) : da.sum(3, false);
        if (version == 2) dA = dA.reshape(batch * time, heads).sum(0, false);
        return version == 3 ? new Tensor[] {result, dbc, dTime, dA, dm.sum(3, false)}
            : new Tensor[] {result, dbc, dTime, dA};
    }
}
