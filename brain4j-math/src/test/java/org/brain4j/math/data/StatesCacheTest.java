package org.brain4j.math.data;

import java.util.concurrent.atomic.AtomicInteger;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class StatesCacheTest {

    @Test
    void closesEveryRecurrentResourceWhenSomeFail() {
        var cache = StatesCache.forDecoding(1);
        var closedResources = new AtomicInteger();
        for (int index = 0; index < 3; index++) {
            boolean fails = index < 2;
            cache.recurrentState(new Object(), AutoCloseable.class, 1, 1, () -> () -> {
                closedResources.incrementAndGet();
                if (fails) {
                    throw new IllegalStateException("Test close failure");
                }
            });
        }

        var failure = assertThrows(IllegalStateException.class, cache::close);
        assertEquals(1, failure.getSuppressed().length);
        cache.close();
        assertEquals(3, closedResources.get());
    }
}
