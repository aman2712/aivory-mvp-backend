const express = require('express');
const cors = require('cors');
const multer = require('multer');
const dotenv = require('dotenv');
const { GoogleGenAI, createUserContent, createModelContent, createPartFromBase64 } = require('@google/genai');

dotenv.config();

const app = express();
const PORT = process.env.PORT || 3000;
const GEMINI_API_KEY = process.env.GEMINI_API_KEY;

if (!GEMINI_API_KEY) {
  console.warn('Warning: GEMINI_API_KEY is not set. Requests to Gemini will fail.');
}

const ai = GEMINI_API_KEY ? new GoogleGenAI({ apiKey: GEMINI_API_KEY }) : null;

app.use(cors());
app.use(express.json());

const upload = multer({
  storage: multer.memoryStorage(),
  limits: { fileSize: 8 * 1024 * 1024 }, // 8MB limit
});

const PROMPT =
  "You are a skincare analysis assistant. Analyze the uploaded face/skin photo and return results in JSON format only, without extra text. The JSON should follow this exact structure: { 'skinType': '<one of: Oily, Dry, Combination, Normal, Sensitive>', 'concerns': ['<list of 1–3 key visible concerns, e.g. acne, redness, pigmentation, fine lines>'], 'moisture': <0-100 integer representing hydration level>, 'oiliness': < 0-100 integer representing oiliness level >, 'sensitivity': < 0-100 integer representing likelihood of irritation / redness >, 'recommendations': [ '<short actionable tip 1>', '<short actionable tip 2>', '<short actionable tip 3>', '<short actionable tip 4>' ]}. Make sure the JSON is valid and minified.";

const CHAT_PROMPT =
  'You are Aivory, a luxury skincare concierge. Reference the provided skin analysis JSON when giving tips, avoid contradictory advice, and keep answers under four sentences. Suggest ingredients or product types aligned with the skin type, hydration, oiliness, concerns, and sensitivity scores.';

async function analyzeSkinPhoto(file) {
  if (!ai) {
    throw new Error('Missing Gemini API key');
  }

  const base64Image = file.buffer.toString('base64');
  const photoPart = createPartFromBase64(base64Image, file.mimetype || 'image/jpeg');

  const response = await ai.models.generateContent({
    model: 'gemini-2.0-flash',
    contents: [
      createUserContent([
        photoPart,
        '\n\n',
        PROMPT,
      ]),
    ],
  });

  const textOutput = response.text;

  if (!textOutput) {
    throw new Error('No response text from Gemini');
  }

  // Gemini sometimes wraps JSON in markdown fences; attempt to extract JSON substring
  const match = textOutput.match(/\{[\s\S]*\}/);
  const jsonString = match ? match[0] : textOutput;

  try {
    return JSON.parse(jsonString);
  } catch (error) {
    console.error('Failed to parse Gemini response', textOutput);
    throw new Error('Gemini returned invalid JSON');
  }
}

async function chatWithAssistant({ message, history = [], analysis }) {
  if (!ai) {
    throw new Error('Missing Gemini API key');
  }

  const contents = [
    createUserContent([
      CHAT_PROMPT,
      '\n\nSkin analysis context:\n',
      typeof analysis === 'object' ? JSON.stringify(analysis) : 'Not provided.',
    ]),
  ];

  for (const entry of Array.isArray(history) ? history : []) {
    if (!entry || typeof entry.content !== 'string' || entry.content.trim().length === 0) continue;
    if (entry.role === 'assistant') {
      contents.push(createModelContent(entry.content));
    } else {
      contents.push(createUserContent(entry.content));
    }
  }

  contents.push(createUserContent(message));

  const response = await ai.models.generateContent({
    model: 'gemini-2.0-flash',
    contents,
  });

  const reply = response.text?.trim();
  if (!reply) {
    throw new Error('No response text from Gemini');
  }

  return reply;
}

app.get('/health', (req, res) => {
  res.json({ status: 'ok' });
});

app.post('/api/analyze', upload.single('photo'), async (req, res) => {
  try {
    if (!req.file) {
      return res.status(400).json({ error: 'Photo is required' });
    }

    const analysis = await analyzeSkinPhoto(req.file);
    res.json({ analysis });
  } catch (error) {
    console.error(error);
    res.status(500).json({ error: error.message || 'Failed to analyze image' });
  }
});

app.post('/api/chat', async (req, res) => {
  try {
    const { message, history = [], analysis } = req.body || {};
    if (!message || typeof message !== 'string') {
      return res.status(400).json({ error: 'Message is required' });
    }

    const reply = await chatWithAssistant({ message, history, analysis });
    res.json({ reply });
  } catch (error) {
    console.error(error);
    res.status(500).json({ error: error.message || 'Failed to chat with assistant' });
  }
});

app.listen(PORT, () => {
  console.log(`Backend listening on http://localhost:${PORT}`);
});
