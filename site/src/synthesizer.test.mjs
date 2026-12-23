import assert from "node:assert/strict";
import { test } from "node:test";
import { bindSynthesizer } from "./synthesizer.js";

// Run the actual worklet at twice the source rate.
const chunkSize = 2400;
let PcmPlayer;
globalThis.sampleRate = 48000;
globalThis.AudioWorkletProcessor = class {
  port = {};
};
globalThis.registerProcessor = (_, processor) => {
  PcmPlayer = processor;
};
await import("../public/demo/pcm-player-worklet.js");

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
    replay.dispatchEvent(new Event("pause"));
  };
  replay.play = async () => {
    replay.paused = false;
    replay.dispatchEvent(new Event("play"));
  };
  function loadWav() {
    replay.currentSrc = replay.src;
    replay.dispatchEvent(new Event("loadedmetadata"));
  }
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
    worker.onmessage({ data: { type, id, pcm: new Float32Array(chunkSize), elapsedMs: 10 } });
  }

  const sources = new Set();
  let player;
  let audioCtx;
  globalThis.AudioWorkletNode = class {
    constructor(_, options) {
      player = new PcmPlayer(options);
      this.port = { postMessage: (data) => player.port.onmessage({ data }) };
      player.port.postMessage = (data) => this.port.onmessage({ data });
    }
    connect() {}
    disconnect() {}
  };
  window.AudioContext = class {
    constructor() {
      audioCtx = this;
    }
    currentTime = 0;
    audioWorklet = useWorklet ? { async addModule() {} } : undefined;
    createBuffer(_, length, rate) {
      return { duration: length / rate, getChannelData: () => new Float32Array(length) };
    }
    createBufferSource() {
      return {
        connect() {},
        start() {
          sources.add(this);
        },
        stop() {
          sources.delete(this);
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
  const queued = () => (useWorklet ? player.queue.length : sources.size);
  const queuedSamples = () =>
    useWorklet ? player.totalQueued : [...sources].reduce((n, s) => n + s.buffer.duration * 24000, 0);
  function finishChunk() {
    if (useWorklet) {
      const output = new Float32Array(128);
      for (let i = 0; i < chunkSize * 2; i += output.length) player.process([], [[output]]);
    } else {
      const [src] = sources;
      sources.delete(src);
      src.onended();
    }
  }
  function playFirstHalfChunk() {
    if (useWorklet) player.process([], [[new Float32Array(chunkSize)]]);
    else audioCtx.currentTime = 0.02 + chunkSize / 24000 / 2;
  }
  return {
    elements,
    replay,
    messages,
    emit,
    queued,
    queuedSamples,
    finishChunk,
    playFirstHalfChunk,
    loadWav,
    controller,
  };
}

for (const useWorklet of [true, false]) {
  const output = useWorklet ? "AudioWorklet" : "scheduled buffers";
  test(`WAV continues from the partial chunk played by ${output}`, async (t) => {
    const { elements, replay, messages, emit, queued, playFirstHalfChunk, loadWav, controller } =
      setup(useWorklet);
    t.after(() => controller.abort());
    await elements.btnSpeak.onclick();
    const id = messages.at(-1).id;
    emit("chunk", id);
    emit("chunk", id);
    emit("done", id);
    playFirstHalfChunk(); // Web Audio continues until the WAV can seek.
    loadWav();
    assert.equal(replay.currentTime, 0.05);
    assert.equal(replay.paused, false);
    assert.equal(queued(), 0);
    assert.equal(elements.btnStop.disabled, false);

    replay.pause();
    replay.currentTime = 0.15;
    await replay.play();
    assert.equal(replay.currentTime, 0.15);
    assert.equal(
      messages.filter((msg) => msg.type === "speak").length,
      1,
      "seeking starts no new worker job",
    );
    assert.equal(elements.downloadWav.href, replay.src);
  });

  test(`Blocked autoplay resumes only the unplayed ${output} samples`, async (t) => {
    const { elements, replay, messages, emit, queuedSamples, playFirstHalfChunk, loadWav, controller } =
      setup(useWorklet);
    t.after(() => controller.abort());
    await elements.btnSpeak.onclick();
    const id = messages.at(-1).id;
    emit("chunk", id);
    emit("chunk", id);
    emit("done", id);
    playFirstHalfChunk();
    replay.play = async () => {
      throw new DOMException("Requires a gesture", "NotAllowedError");
    };
    loadWav();
    await Promise.resolve();
    assert.equal(replay.paused, true);
    assert.equal(replay.currentTime, 0.05);
    assert.equal(queuedSamples(), 1.5 * chunkSize);
    assert.equal(elements.btnStop.disabled, false);
    elements.btnStop.onclick();
    assert.equal(queuedSamples(), 0);
  });

  test(`Speak and replay are exclusive with ${output}`, async (t) => {
    const { elements, replay, messages, emit, queued, controller } = setup(useWorklet);
    t.after(() => controller.abort());

    await elements.btnSpeak.onclick();
    const first = messages.at(-1).id;
    emit("chunk", first);
    emit("chunk", first);
    emit("done", first);
    const wav = replay.src;
    const status = elements.monitorStatus.textContent;
    assert.equal(queued(), 2);
    replay.play();
    assert.equal(queued(), 0, "play clears speech still queued after synthesis");
    assert.equal(elements.monitorStatus.textContent, status);

    const next = elements.btnSpeak.onclick();
    assert.ok(replay.paused, "Speak pauses the WAV immediately");
    await next;
    const second = messages.at(-1).id;
    replay.dispatchEvent(new Event("play")); // Late event from the already paused WAV.
    emit("chunk", second);
    assert.equal(queued(), 1);
    replay.play();
    assert.equal(messages.at(-1).type, "cancel");
    emit("chunk", second);
    emit("done", second);
    emit("error", second);
    assert.equal(queued(), 0, "late chunks cannot restart speech");
    assert.doesNotMatch(elements.monitorStatus.textContent, /Error/);
    assert.equal(replay.src, wav);
    assert.equal(elements.downloadWav.href, wav);
    assert.equal(elements.btnSpeak.disabled, false);
    assert.equal(elements.btnStop.disabled, false, "the replay is still playing");

    const pending = elements.btnSpeak.onclick();
    replay.play();
    await pending;
    assert.equal(messages.filter((msg) => msg.type === "speak").length, 2);
    assert.equal(elements.btnSpeak.disabled, false);
    assert.equal(replay.paused, false);
  });

  test(`Stop follows playback after synthesis with ${output}`, async (t) => {
    const { elements, replay, messages, emit, queued, finishChunk, loadWav, controller } = setup(useWorklet);
    t.after(() => controller.abort());
    const { btnSpeak, btnStop } = elements;
    await btnSpeak.onclick();
    const first = messages.at(-1).id;
    emit("chunk", first);
    finishChunk();
    assert.equal(btnStop.disabled, false, "a gap during synthesis is not the end");
    emit("chunk", first);
    emit("chunk", first);
    emit("done", first);
    assert.equal(btnSpeak.disabled, false);
    assert.equal(btnStop.disabled, false);
    finishChunk();
    assert.equal(btnStop.disabled, false, "another chunk is queued");
    finishChunk();
    assert.equal(btnStop.disabled, true, "playback ended naturally");
    loadWav();
    assert.equal(replay.paused, true, "a fully played clip must not restart");

    await btnSpeak.onclick();
    const second = messages.at(-1).id;
    emit("chunk", second);
    emit("done", second);
    const wav = replay.src;
    btnStop.onclick();
    loadWav();
    assert.equal(replay.paused, true, "late WAV metadata cannot undo Stop");
    assert.equal(queued(), 0);
    assert.equal(btnStop.disabled, true);
    assert.equal(messages.at(-1).type, "speak", "a completed job needs no cancellation");
    assert.equal(elements.downloadWav.href, wav);

    replay.play();
    assert.equal(btnStop.disabled, false);
    replay.pause();
    assert.equal(btnStop.disabled, true);
    replay.play();
    replay.currentTime = 0.05;
    btnStop.onclick();
    assert.equal(replay.paused, true);
    assert.equal(replay.currentTime, 0);
    assert.equal(btnStop.disabled, true);
    assert.equal(replay.src, wav);
  });
}
