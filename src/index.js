const GEMINI_HOST = 'generativelanguage.googleapis.com';
const GEMINI_PATH = '/ws/google.ai.generativelanguage.v1alpha.GenerativeService.BidiGenerateContent';
const PBX_FRAME_BYTES = 320;
const PBX_FRAME_MS = 20;

function pcm8kTo16k(bytes) {
  const out = new Uint8Array(bytes.length * 2);
  const dvIn = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const dvOut = new DataView(out.buffer);
  for (let i = 0; i + 1 < bytes.length; i += 2) {
    const sample = dvIn.getInt16(i, true);
    dvOut.setInt16(i * 2, sample, true);
    dvOut.setInt16(i * 2 + 2, sample, true);
  }
  return out;
}

function pcm24kTo8k(bytes) {
  const count = Math.floor(bytes.length / 6);
  const out = new Uint8Array(count * 2);
  const dvIn = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const dvOut = new DataView(out.buffer);
  for (let i = 0; i < count; i++) {
    let sum = 0;
    for (let j = 0; j < 3; j++) sum += dvIn.getInt16(i * 6 + j * 2, true);
    dvOut.setInt16(i * 2, Math.round(sum / 3), true);
  }
  return out;
}

function pcmRms(bytes) {
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let sum = 0;
  let samples = 0;
  for (let i = 0; i + 1 < bytes.length; i += 2) {
    const sample = dv.getInt16(i, true);
    sum += sample * sample;
    samples++;
  }
  return samples ? Math.sqrt(sum / samples) : 0;
}

function bytesToBase64(bytes) {
  let binary = '';
  for (let i = 0; i < bytes.length; i += 0x8000) {
    binary += String.fromCharCode(...bytes.subarray(i, Math.min(i + 0x8000, bytes.length)));
  }
  return btoa(binary);
}

function base64ToBytes(value) {
  const binary = atob(value);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
  return bytes;
}

function concatBytes(a, b) {
  const out = new Uint8Array(a.length + b.length);
  out.set(a, 0); out.set(b, a.length);
  return out;
}

function websocketKey() {
  const bytes = crypto.getRandomValues(new Uint8Array(16));
  let binary = '';
  for (const byte of bytes) binary += String.fromCharCode(byte);
  return btoa(binary);
}

function encodeWsFrame(payloadBytes, opcode = 0x1, masked = true) {
  const length = payloadBytes.length;
  let header;
  if (length < 126) {
    header = new Uint8Array(masked ? 6 : 2);
    header[1] = length | (masked ? 0x80 : 0);
    if (length < 126) header[0] = 0x80 | opcode;
  } else if (length < 65536) {
    header = new Uint8Array(masked ? 8 : 4);
    header[0] = 0x80 | opcode;
    header[1] = 126 | (masked ? 0x80 : 0);
    new DataView(header.buffer).setUint16(masked ? 2 : 2, length, false);
  } else {
    header = new Uint8Array(masked ? 14 : 10);
    header[0] = 0x80 | opcode;
    header[1] = 127 | (masked ? 0x80 : 0);
    new DataView(header.buffer).setBigUint64(masked ? 2 : 2, BigInt(length), false);
  }

  let maskOffset = 2;
  if (length < 126) maskOffset = 2;
  else if (length < 65536) maskOffset = 4;
  else maskOffset = 10;

  if (!masked) return concatBytes(header, payloadBytes);

  const mask = crypto.getRandomValues(new Uint8Array(4));
  header.set(mask, maskOffset);
  const frame = new Uint8Array(header.length + payloadBytes.length);
  frame.set(header, 0);
  for (let i = 0; i < payloadBytes.length; i++) {
    frame[header.length + i] = payloadBytes[i] ^ mask[i % 4];
  }
  return frame;
}

function getGroqApiKeys(env) {
  const keys = [];
  const add = value => {
    for (const key of String(value || '').split(',')) {
      const trimmed = key.trim();
      if (trimmed && !keys.includes(trimmed)) keys.push(trimmed);
    }
  };
  add(env.GROQ_API_KEYS);
  for (let i = 1; i <= 20; i++) add(env[`GROQ_API_KEY_${i}`]);
  add(env.GROQ_API_KEY);
  return keys;
}

function shouldTryNextGroqKey(status, detail) {
  if ([401, 402, 403, 429, 500, 502, 503, 504].includes(status)) return true;
  return /(?:credit|quota|rate.?limit|too many|insufficient|unauthori[zs]ed|invalid.*api.*key|bot.?check)/iu.test(detail);
}

async function searchWebWithGroq(query, env) {
  const keys = getGroqApiKeys(env);
  if (!keys.length) throw new Error('חיפוש באינטרנט אינו מוגדר בשרת (חסרים GROQ_API_KEY או GROQ_API_KEYS).');

  const failures = [];
  for (let index = 0; index < keys.length; index++) {
    let response;
    let result;
    try {
      response = await fetch('https://api.groq.com/openai/v1/chat/completions', {
        method: 'POST',
        headers: {
          Authorization: `Bearer ${keys[index]}`,
          'Content-Type': 'application/json'
        },
        body: JSON.stringify({
          model: env.GROQ_SEARCH_MODEL || 'openai/gpt-oss-120b',
          messages: [
            { role: 'system', content: 'ענה בעברית. חפש באינטרנט מידע עדכני ורלוונטי לשאילתה. סכם בקצרה, הבחן בין עובדות לאי-ודאות וכלול מקורות רלוונטיים.' },
            { role: 'user', content: query }
          ],
          tools: [{ type: 'browser_search' }]
        }),
        signal: AbortSignal.timeout(30000)
      });
      result = await response.json().catch(() => null);
    } catch (error) {
      failures.push(`מפתח ${index + 1}: ${error.message}`);
      continue;
    }

    if (response.ok) {
      const content = result?.choices?.[0]?.message?.content;
      if (typeof content !== 'string' || !content.trim()) {
        failures.push(`מפתח ${index + 1}: Groq returned an empty search result`);
        continue;
      }
      if (index > 0) console.log('Groq search succeeded with fallback key', index + 1);
      return content.trim().slice(0, 12000);
    }

    const detail = result?.error?.message || `Groq returned HTTP ${response.status}`;
    failures.push(`מפתח ${index + 1}: ${detail}`);
    if (index === keys.length - 1 || !shouldTryNextGroqKey(response.status, detail)) {
      throw new Error(detail);
    }
  }

  throw new Error(`כל מפתחות Groq שנבדקו נכשלו: ${failures.join('; ')}`);
}

export default {
  async fetch(request, env, ctx) {
    const url = new URL(request.url);
    console.log('request received', {
      method: request.method,
      host: url.host,
      path: url.pathname,
      upgrade: request.headers.get('Upgrade') || '',
      hasAuthorization: Boolean(request.headers.get('Authorization'))
    });
    if (url.pathname === '/' ) return new Response('ok', { headers: { 'Content-Type': 'text/plain' } });
    if (url.pathname === '/health') return Response.json({ ok: true, geminiConfigured: !!env.GEMINI_API_KEY, webSearchConfigured: getGroqApiKeys(env).length > 0, groqApiKeyCount: getGroqApiKeys(env).length });
    if (url.pathname !== '/voice') return new Response('Not Found', { status: 404 });

    if (request.headers.get('Upgrade')?.toLowerCase() !== 'websocket') {
      console.warn('rejected /voice request without WebSocket upgrade');
      return new Response('Expected Upgrade: websocket', { status: 426 });
    }
    if (env.STREAM_SECRET && request.headers.get('Authorization') !== `Bearer ${env.STREAM_SECRET}`) {
      console.warn('rejected /voice WebSocket: invalid Authorization header');
      return new Response('Unauthorized', { status: 401 });
    }

    const pair = new WebSocketPair();
    const pbx = pair[0];
    const server = pair[1];
    server.accept();
    console.log('PBX WebSocket accepted');

    const state = {
      geminiReady: false,
      geminiClosed: false,
      geminiSocket: null,
      pbxQueue: [],
      aiSpeaking: false,
      droppingAudio: false,
      loudFrames: 0,
      timer: null,
      call: { callId: '', closing: false }
    };

    const sendPbxJson = value => {
      if (server.readyState === 1) server.send(JSON.stringify(value));
    };

    const clearPbx = reason => {
      const hadAudio = state.aiSpeaking || state.pbxQueue.length > 0;
      state.pbxQueue = [];
      state.aiSpeaking = false;
      if (state.timer) { clearInterval(state.timer); state.timer = null; }
      if (hadAudio) sendPbxJson({ type: 'clear' });
      console.log(state.call.callId, 'clear playback:', reason);
    };

    const pumpPbx = () => {
      if (server.readyState !== 1) { if (state.timer) clearInterval(state.timer); state.timer = null; return; }
      if (!state.pbxQueue.length) {
        if (state.timer) clearInterval(state.timer); state.timer = null;
        state.aiSpeaking = false;
        return;
      }
      let remaining = state.pbxQueue[0];
      let frame;
      if (remaining.length <= PBX_FRAME_BYTES) {
        frame = remaining;
        state.pbxQueue.shift();
      } else {
        frame = remaining.subarray(0, PBX_FRAME_BYTES);
        state.pbxQueue[0] = remaining.subarray(PBX_FRAME_BYTES);
      }
      server.send(frame);
    };

    const enqueuePbx = bytes => {
      if (!bytes.length) return;
      state.pbxQueue.push(bytes);
      state.aiSpeaking = true;
      if (!state.timer) state.timer = setInterval(pumpPbx, PBX_FRAME_MS);
    };

    const sendGeminiJson = value => {
      if (!state.geminiReady || !state.geminiSocket || state.geminiSocket.readyState !== 1) return;
      state.geminiSocket.send(JSON.stringify(value));
    };

    const sendGeminiAudio = async bytes => {
      if (!state.geminiReady) return;
      const pcm16k = pcm8kTo16k(bytes);
      await sendGeminiJson({ realtimeInput: { audio: { mimeType: 'audio/pcm;rate=16000', data: bytesToBase64(pcm16k) } } });
    };

    const openGemini = async () => {
      if (!env.GEMINI_API_KEY) {
        console.error('GEMINI_API_KEY is missing');
        if (server.readyState === 1) server.close(1011, 'AI service not configured');
        return;
      }

      try {
        const endpoint = `https://${GEMINI_HOST}${GEMINI_PATH}?key=${encodeURIComponent(env.GEMINI_API_KEY)}`;
        const response = await fetch(endpoint, {
          headers: {
            Upgrade: 'websocket',
            Connection: 'Upgrade',
            Origin: 'https://generativelanguage.googleapis.com'
          }
        });

        console.log(state.call.callId, 'Gemini upgrade response:', response.status, 'webSocket:', !!response.webSocket);
        if (response.status !== 101 || !response.webSocket) {
          throw new Error(`Gemini WebSocket upgrade failed: HTTP ${response.status}`);
        }

        const gemini = response.webSocket;
        gemini.accept();
        state.geminiSocket = gemini;

        gemini.addEventListener('message', async event => {
          let message;
          try {
            const text = typeof event.data === 'string' ? event.data : await event.data.text();
            message = JSON.parse(text);
          } catch (error) {
            console.error('invalid Gemini message:', error.message);
            return;
          }

          if (message.setupComplete) {
            state.geminiReady = true;
            console.log(state.call.callId, 'Gemini setup complete');
            sendGeminiJson({
              clientContent: {
                turns: [{ role: 'user', parts: [{ text: 'פתח את השיחה ואמור בדיוק: "שלום, איך אוכל לעזור לך היום?"' }] }],
                turnComplete: true
              }
            });
            return;
          }

          if (message.toolCall) {
            for (const call of message.toolCall.functionCalls || []) {
              if (call.name !== 'search_web') continue;
              let toolResponse;
              try {
                const query = typeof call.args?.query === 'string' ? call.args.query.trim() : '';
                if (!query || query.length > 1000) throw new Error('שאילתת החיפוש ריקה או ארוכה מדי.');
                toolResponse = { results: await searchWebWithGroq(query, env) };
              } catch (error) {
                toolResponse = { error: error.message };
              }
              sendGeminiJson({
                toolResponse: {
                  functionResponses: [{ id: call.id, name: call.name, response: toolResponse }]
                }
              });
            }
          }

          const serverContent = message.serverContent;
          if (serverContent?.interrupted) clearPbx('Gemini detected caller interruption');

          for (const part of serverContent?.modelTurn?.parts || []) {
            if (state.droppingAudio) continue;
            const inline = part.inlineData || part.inline_data;
            if (!inline?.data) continue;
            const pcm = base64ToBytes(inline.data);
            const rate = Number(/rate=(\d+)/i.exec(inline.mimeType || inline.mime_type || '')?.[1]) || 24000;
            const pcm8k = rate === 8000 ? pcm : pcm24kTo8k(pcm);
            enqueuePbx(pcm8k);
          }

          if (serverContent?.turnComplete) state.droppingAudio = false;
          if (message.error) console.error(state.call.callId, 'Gemini Live error:', JSON.stringify(message.error));
        });

        gemini.addEventListener('close', event => {
          state.geminiReady = false;
          state.geminiClosed = true;
          console.log(state.call.callId, 'Gemini WebSocket closed', event.code, event.reason);
          if (server.readyState === 1 && !state.call.closing) {
            server.close(1011, 'AI session closed');
          }
        });

        gemini.addEventListener('error', () => {
          console.error(state.call.callId, 'Gemini WebSocket error');
          if (server.readyState === 1) server.close(1011, 'AI session failed');
        });

        gemini.send(JSON.stringify({
          setup: {
            model: `models/${env.GEMINI_LIVE_MODEL || 'gemini-4-live'}`,
            generationConfig: {
              responseModalities: ['AUDIO'],
              speechConfig: { voiceConfig: { prebuiltVoiceConfig: { voiceName: env.GEMINI_VOICE || 'Sadaltager' } } }
            },
            systemInstruction: { parts: [{ text: `${env.SYSTEM_INSTRUCTION || 'אתה עוזר קולי בעברית לשיחות טלפון. דבר בעברית טבעית ובצורה מכובדת.'}\n\nכאשר המשתמש מבקש חיפוש באינטרנט או מידע עדכני, השתמש בכלי search_web ולא להמציא תשובה.` }] },
            tools: [{ functionDeclarations: [{ name: 'search_web', description: 'חיפוש מידע עדכני באינטרנט', parameters: { type: 'OBJECT', properties: { query: { type: 'STRING', description: 'שאילתת חיפוש' } }, required: ['query'] } }] }]
          }
        }));
      } catch (error) {
        console.error(state.call.callId, 'Gemini WebSocket error:', error.message);
        if (server.readyState === 1) server.close(1011, 'AI session failed');
      }
    };

    server.addEventListener('message', async event => {
      if (typeof event.data !== 'string') {
        let bytes;
        if (event.data instanceof ArrayBuffer) bytes = new Uint8Array(event.data);
        else if (ArrayBuffer.isView(event.data)) bytes = new Uint8Array(event.data.buffer, event.data.byteOffset, event.data.byteLength);
        else if (event.data instanceof Blob) bytes = new Uint8Array(await event.data.arrayBuffer());
        else bytes = new Uint8Array(0);
        const rms = pcmRms(bytes);
        if (state.aiSpeaking) {
          state.loudFrames = rms >= (Number(env.BARGE_IN_RMS) || 800) ? state.loudFrames + 1 : 0;
          if (state.loudFrames >= (Number(env.BARGE_IN_FRAMES) || 3)) { clearPbx('caller speech detected'); state.loudFrames = 0; }
        }
        await sendGeminiAudio(bytes);
        return;
      }
      let message;
      try { message = JSON.parse(event.data); } catch { return; }
      if (message.type === 'start') {
        state.call.callId = String(message.callId || crypto.randomUUID());
        console.log(state.call.callId, 'PBX start event received');
        ctx.waitUntil(openGemini());
      } else if (message.type === 'dtmf') {
        await sendGeminiJson({ clientContent: { turns: [{ role: 'user', parts: [{ text: `המתקשר הקיש את המקש ${String(message.digit || '').slice(0, 1)}.` }] }], turnComplete: true } });
      } else if (message.type === 'hangup') {
        state.call.closing = true;
        if (state.geminiSocket && state.geminiSocket.readyState === 1) state.geminiSocket.close(1000, 'Call ended');
        if (server.readyState === 1) server.close(1000, 'Call ended');
      }
    });

    server.addEventListener('close', () => {
      state.call.closing = true;
      if (state.timer) clearInterval(state.timer);
      if (state.geminiSocket && state.geminiSocket.readyState === 1) {
        state.geminiSocket.close(1000, 'PBX connection closed');
      }
    });

    return new Response(null, { status: 101, webSocket: pbx });
  }
};
