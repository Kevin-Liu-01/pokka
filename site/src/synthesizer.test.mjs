import assert from "node:assert/strict";
import { test } from "node:test";
import { bindSynthesizer } from "./synthesizer.js";

// Drive the real demo controller without downloading the model or opening an audio device.
function setup(useWorklet) {
  const elements = {};
  function getElementById(id) {
    if (id === "waveCanvas") return null;
    return (elements[id] ??= Object.assign(new EventTarget(), { classList: { toggle() {} } }));
  }
  globalThis.document = { getElementById };
  globalThis.window = new EventTarget();
  getElementById("textInput").value = "Hello";
  const replay = getElementById("replayAudio");
  replay.pause = () => {
    replay.paused = true;
  };
  replay.play = () => {
    replay.paused = false;
    replay.dispatchEvent(new Event("play"));
  };
  replay.pause();

  let worker;
  const messages = [];
  globalThis.Worker = class {
    constructor() {
      worker = this;
    }
    postMessage(msg) {
      messages.push(msg);
      if (msg.type === "load") queueMicrotask(() => emit("loaded"));
    }
    terminate() {}
  };
  function emit(type, id) {
    worker.onmessage({ data: { type, id, pcm: new Float32Array(2400), elapsedMs: 10 } });
  }

  const queued = new Set();
  globalThis.AudioWorkletNode = class {
    port = { postMessage: (msg) => (msg === "clear" ? queued.clear() : queued.add(msg)) };
    connect() {}
    disconnect() {}
  };
  window.AudioContext = class {
    currentTime = 0;
    audioWorklet = useWorklet ? { async addModule() {} } : undefined;
    createBuffer(_, length, rate) {
      return { duration: length / rate, getChannelData: () => new Float32Array(length) };
    }
    createBufferSource() {
      return {
        connect() {},
        start() {
          queued.add(this);
        },
        stop() {
          queued.delete(this);
        },
      };
    }
    close() {}
  };

  const controller = new AbortController();
  const root = { querySelector: () => replay };
  bindSynthesizer(
    root,
    controller.signal,
    () => ({}),
    () => {},
  );
  return { elements, replay, messages, emit, queued, controller };
}

for (const useWorklet of [true, false]) {
  test(`Speak and replay are exclusive with ${useWorklet ? "AudioWorklet" : "scheduled buffers"}`, async (t) => {
    const { elements, replay, messages, emit, queued, controller } = setup(useWorklet);
    t.after(() => controller.abort());

    await elements.btnSpeak.onclick();
    const first = messages.at(-1).id;
    emit("chunk", first);
    emit("chunk", first);
    emit("done", first);
    const wav = replay.src;
    const status = elements.monitorStatus.textContent;
    assert.equal(queued.size, 2);
    replay.play();
    assert.equal(queued.size, 0, "play clears speech still queued after synthesis");
    assert.equal(elements.monitorStatus.textContent, status);

    const next = elements.btnSpeak.onclick();
    assert.ok(replay.paused, "Speak pauses the WAV immediately");
    await next;
    const second = messages.at(-1).id;
    replay.dispatchEvent(new Event("play")); // Late event from the already paused WAV.
    emit("chunk", second);
    assert.equal(queued.size, 1);
    replay.play();
    assert.equal(messages.at(-1).type, "cancel");
    emit("chunk", second);
    emit("done", second);
    emit("error", second);
    assert.equal(queued.size, 0, "late chunks cannot restart speech");
    assert.doesNotMatch(elements.monitorStatus.textContent, /Error/);
    assert.equal(replay.src, wav);
    assert.equal(elements.downloadWav.href, wav);
    assert.equal(elements.btnSpeak.disabled, false);
    assert.equal(elements.btnStop.disabled, true);

    const pending = elements.btnSpeak.onclick();
    replay.play();
    await pending;
    assert.equal(messages.filter((msg) => msg.type === "speak").length, 2);
    assert.equal(elements.btnSpeak.disabled, false);
    assert.equal(replay.paused, false);
  });
}
