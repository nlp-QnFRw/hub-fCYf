const SAMPLE_RATE = 16000;

function wave(chunks, rate) {
  const length = chunks.reduce((sum,chunk)=>sum+chunk.length,0);
  const input = new Float32Array(length);
  let cursor = 0;
  for (const chunk of chunks) {
    input.set(chunk,cursor);
    cursor += chunk.length;
  }
  const ratio = rate / SAMPLE_RATE;
  const count = Math.floor(length / ratio);
  const data = new DataView(new ArrayBuffer(44+count*2));
  const string = (offset,text) => [...text].forEach((char,index)=>data.setUint8(offset+index,char.charCodeAt(0)));
  string(0,"RIFF"); data.setUint32(4,36+count*2,true); string(8,"WAVE"); string(12,"fmt ");
  data.setUint32(16,16,true); data.setUint16(20,1,true); data.setUint16(22,1,true);
  data.setUint32(24,SAMPLE_RATE,true); data.setUint32(28,SAMPLE_RATE*2,true);
  data.setUint16(32,2,true); data.setUint16(34,16,true); string(36,"data"); data.setUint32(40,count*2,true);
  for (let i=0;i<count;i++) {
    const start = Math.floor(i*ratio);
    const end = Math.max(start+1,Math.floor((i+1)*ratio));
    let value = 0;
    for(let j=start;j<end;j++) value += input[j] || 0;
    const clipped = Math.min(1,Math.max(-1,value/(end-start)));
    data.setInt16(44+i*2,clipped*(clipped<0?32768:32767),true);
  }
  return new Blob([data.buffer],{type:"audio/wav"});
}

export async function startRecorder() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) throw new Error("录音需要本机安全地址及麦克风。");
  const stream = await navigator.mediaDevices.getUserMedia({audio:{channelCount:1,echoCancellation:true}});
  let context;
  try {
    const Audio = window.AudioContext || window.webkitAudioContext;
    context = new Audio();
    await context.resume();
    const source = context.createMediaStreamSource(stream);
    const analyser = context.createAnalyser();
    analyser.fftSize = 512;
    analyser.smoothingTimeConstant = 0.65;
    const spectrum = new Uint8Array(analyser.frequencyBinCount);
    const chunks = [];
    let processor;
    if (context.audioWorklet && typeof AudioWorkletNode !== "undefined") {
      await context.audioWorklet.addModule("/assets/pcm.js");
      processor = new AudioWorkletNode(context,"automation-pcm");
      processor.port.onmessage = event => chunks.push(event.data);
    } else {
      processor = context.createScriptProcessor(2048,1,1);
      processor.onaudioprocess = event => chunks.push(new Float32Array(event.inputBuffer.getChannelData(0)));
    }
    const mute = context.createGain();
    mute.gain.value = 0;
    source.connect(analyser).connect(processor).connect(mute).connect(context.destination);
    const levels = count => {
      analyser.getByteFrequencyData(spectrum);
      return Array.from({length:count}, (_,index) => {
        const band = Math.floor(2 + Math.pow(index / Math.max(1,count-1), 1.75) * 69);
        const amplitude = Math.max(spectrum[band],spectrum[band+1],spectrum[band+2]) / 255;
        return 0.13 + amplitude * 0.87;
      });
    };
    return {levels, stop: async () => {
      const rate = context.sampleRate;
      source.disconnect();
      stream.getTracks().forEach(track=>track.stop());
      await context.close();
      return wave(chunks,rate);
    }};
  } catch (error) {
    stream.getTracks().forEach(track=>track.stop());
    if (context) await context.close();
    throw error;
  }
}

export async function submitAudio(blob,name) {
  const form = new FormData();
  form.append("audio",blob,name);
  const response = await fetch("/api/asr",{method:"POST",headers:{"X-Workbench-Request":"1"},body:form});
  const result = await response.json();
  if (!response.ok) throw new Error(result.detail || "音频转写失败");
  return result.text;
}
