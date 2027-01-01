class AutomationPcm extends AudioWorkletProcessor {
  constructor() {
    super();
    this.buffer = new Float32Array(2048);
    this.cursor = 0;
  }

  process(inputs) {
    const channel = inputs[0] && inputs[0][0];
    if (!channel) return true;
    for (const value of channel) {
      this.buffer[this.cursor++] = value;
      if (this.cursor===this.buffer.length) {
        this.port.postMessage(this.buffer,[this.buffer.buffer]);
        this.buffer = new Float32Array(2048);
        this.cursor = 0;
      }
    }
    return true;
  }
}

registerProcessor("automation-pcm",AutomationPcm);
