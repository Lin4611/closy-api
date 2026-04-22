import { GoogleGenAI } from '@google/genai';
import { config } from '../config/env';
import { OUTFIT_ADJUSTMENT_SYSTEM_INSTRUCTION, OUTFIT_SYSTEM_INSTRUCTION, VIRTUAL_OUTFIT_BASE_DIRECTIVES } from '../constants/gemini';
import { OutfitAdjustmentContext, OutfitContext, GeminiOutfitResponse, VirtualOutfitItem } from '../types/gemini';
import { preprocessMannequinImage, postProcessGeneratedImage } from '../utils/outfitImage';
import { abortable } from '../utils/abortable';

const aiInstance = new GoogleGenAI({ apiKey: config.GEMINI_API_KEY });

function buildOutfitPrompt(context: OutfitContext): string {
  const { gender, occasion, styles, colors, items } = context;

  const itemList = items
    .map((item, i) => {
      return `${i + 1}. 圖片URL: ${item.cloudImgUrl} | 類別: ${item.category} | 名稱: ${item.name} | 顏色: ${item.color} | 場合: ${item.occasions.join('、')} | 季節: ${item.seasons.join('、')}`;
    })
    .join('\n');

  return `
## 使用者資訊
- 性別：${gender === 'male' ? '男' : '女'}
- 場合：${occasion}
- 偏好風格：${styles.join('、') || '無'}
- 偏好色系：${colors.join('、') || '無'}

## 衣櫃清單
${itemList || '（無衣物）'}

## 天氣資訊
- 天氣：${context.weather.temperature} | ${context.weather.weatherDescription}
    `.trim();
}

function isValidGeminiResponse(value: unknown): value is GeminiOutfitResponse {
  return (
    typeof value === 'object' &&
    value !== null &&
    Array.isArray((value as GeminiOutfitResponse).selectedItems) &&
    (value as GeminiOutfitResponse).selectedItems.every(
      (item) =>
        typeof item === 'object' &&
        item !== null &&
        typeof (item as { category: string; cloudImgUrl: string; name: string; brand: string }).category === 'string' &&
        typeof (item as { category: string; cloudImgUrl: string; name: string; brand: string }).cloudImgUrl === 'string' &&
        typeof (item as { category: string; cloudImgUrl: string; name: string; brand: string }).name === 'string' &&
        typeof (item as { category: string; cloudImgUrl: string; name: string; brand: string }).brand === 'string'
    ) &&
    typeof (value as GeminiOutfitResponse).reasoning === 'string'
  );
}

export async function generateOutfitRecommendation(context: OutfitContext): Promise<GeminiOutfitResponse> {
  const prompt = buildOutfitPrompt(context);

  const response = await aiInstance.models.generateContent({
    model: 'gemini-3-flash-preview',
    contents: prompt,
    config: {
      systemInstruction: OUTFIT_SYSTEM_INSTRUCTION,
      responseMimeType: 'application/json',
    },
  });

  const text = response.text;
  if (!text) {
    throw { statusCode: 500, message: 'AI 未回傳結果，請稍後再試' };
  }

  let parsed: unknown;
  try {
    parsed = JSON.parse(text);
  } catch {
    throw { statusCode: 500, message: 'AI 推薦結果格式錯誤' };
  }

  if (!isValidGeminiResponse(parsed)) {
    throw { statusCode: 500, message: 'AI 推薦結果格式錯誤' };
  }

  return parsed;
}

// 微調 prompt：沿用 buildOutfitPrompt 主體，附加目前穿搭與調整需求
function buildAdjustmentPrompt(context: OutfitAdjustmentContext): string {
  const basePrompt = buildOutfitPrompt(context);
  const currentList = context.currentSelectedItems
    .map((item, i) => `${i + 1}. 類別: ${item.category} | 名稱: ${item.name} | 品牌: ${item.brand || '無'} | URL: ${item.cloudImgUrl}`)
    .join('\n');

  return `${basePrompt}

## 目前已選穿搭
${currentList}

## 本次調整需求
${context.adjustmentPrompt}`;
}

function buildVirtualOutfitPrompt(clothesItems: VirtualOutfitItem[]): string {
  const hasDress = clothesItems.some(item => item.category === 'dress');
  const hasTop = clothesItems.some(item => item.category === 'top');
  const hasLowerBody = clothesItems.some(item => ['bottom', 'skirt'].includes(item.category));
  const hasOuterwear = clothesItems.some(item => item.category === 'outerwear');
  const hasShoes = clothesItems.some(item => item.category === 'shoes');

  // 1. 核心指令：固定人台與 #fafafa 背景
  const coreDirectives = [
    "Your task is garment compositing only: place the provided garments onto the fixed base mannequin and preserve the original mannequin, framing, and background outside garment placement areas.",
    "Hard constraints: preserve the base mannequin's original front-facing standing pose, centered full-body framing, body proportions, and viewing angle.",
    "The mannequin must remain centered with the same full-body framing and scale as the base image. Do not shift, crop, resize, or restyle the mannequin.",
    "The background must remain clean off-white (hex #fafafa). Do not add gradients, shadows, floor, wall, or any environmental elements.",
    "Do not generate a new scene, studio set, or decorative background. The output must stay a simple clean off-white ecommerce background only.",
    "Restrict edits to garment placement areas only. Do not repaint or alter empty background regions outside the mannequin silhouette."
  ];

  // 2. 模式專屬規則
  let modeLines: string[] = [];
  if (hasDress) {
    modeLines = [
      "The outfit is a dress-based look. The dress must remain a single main garment worn on the mannequin body.",
      "Do not turn the dress into separates and do not invent extra layers.",
      "Dress shoulders must align closely with the mannequin shoulders. The bodice should fit naturally to the torso.",
      "If outerwear is present, treat it as a clearly separate outer layer over the dress. Maintain visible layering."
    ];
  } else if (hasTop || hasLowerBody) {
    modeLines = [
      "The outfit is a separates look. The top and the bottom/skirt must remain separate garments.",
      "Do not merge the top and lower piece into one dress or jumpsuit.",
      "The waist connection must look natural and aligned, without a floating gap or artificial edges.",
      "Preserve the original top hem silhouette. Do not fully tuck the top unless it looks natural."
    ];
  }

  // 3. 外套與鞋子細節
  const detailLines: string[] = [];
  if (hasOuterwear) {
    detailLines.push(
      "Outerwear is an outer layer only and must not replace the main clothing.",
      "Preserve outerwear sleeves from shoulder to wrist. Do not crop, shorten, or reduce it to a vest.",
      "Outer sleeves must remain symmetrical and extend naturally to both sides."
    );
  }

  if (hasShoes) {
    detailLines.push(
      "Shoes must be worn naturally on both feet of the mannequin. Align them with the mannequin's stance.",
      "Render exactly one intended pair of shoes only. Do not duplicate or place them beside the mannequin.",
      "Do not render shoes as standalone product objects; they must be wearable on the mannequin."
    );
  }

  // 4. 衣物參考列表
  const referenceLines = clothesItems.map((item, i) => {
    return `Reference image ${i + 2}: ${item.category} reference. Preserve the exact garment identity, silhouette, color, and material.`;
  });

  return [
    ...coreDirectives,
    "--- MODE RULES ---",
    ...modeLines,
    "--- DETAIL RULES ---",
    ...detailLines,
    "--- GARMENT REFERENCES ---",
    "Reference image 1: Fixed base mannequin on an off-white (#fafafa) background.",
    ...referenceLines,
  ].join('\n');
}

// 呼叫 Gemini 文字模型，依調整需求從衣櫃挑出新的 selectedItems
// signal 為選填，未傳入時行為與舊版一致
export async function adjustOutfitSelection(
  context: OutfitAdjustmentContext,
  signal?: AbortSignal
): Promise<GeminiOutfitResponse> {
  const prompt = buildAdjustmentPrompt(context);

  const response = await abortable(
    aiInstance.models.generateContent({
      model: 'gemini-3-flash-preview',
      contents: prompt,
      config: {
        systemInstruction: OUTFIT_ADJUSTMENT_SYSTEM_INSTRUCTION,
        responseMimeType: 'application/json',
      },
    }),
    signal
  );

  const text = response.text;
  if (!text) {
    throw { statusCode: 500, message: 'AI 未回傳結果，請稍後再試' };
  }

  let parsed: unknown;
  try {
    parsed = JSON.parse(text);
  } catch {
    throw { statusCode: 500, message: 'AI 微調結果格式錯誤' };
  }

  if (!isValidGeminiResponse(parsed)) {
    throw { statusCode: 500, message: 'AI 微調結果格式錯誤' };
  }

  return parsed;
}

// signal 為選填，未傳入時行為與舊版一致（home.ts 推薦流程不傳 signal）
export async function generateVirtualOutfitImage(
  modelBuffer: Buffer,
  clothesItems: VirtualOutfitItem[],
  signal?: AbortSignal
): Promise<Buffer> {
  const strictPrompt = buildVirtualOutfitPrompt(clothesItems);
  const processedModelBuffer = await preprocessMannequinImage(modelBuffer);

  const response = await abortable(
    aiInstance.models.generateContent({
      model: 'gemini-2.5-flash-image',
      contents: [
        {
          role: 'user',
          parts: [
            { text: strictPrompt },
            // Reference image 1: Mannequin
            { inlineData: { mimeType: 'image/png', data: processedModelBuffer.toString('base64') } },
            // Reference image 2, 3...: Garments
            ...clothesItems.map(item => ({
              inlineData: { mimeType: 'image/png', data: item.buffer.toString('base64') },
            })),
          ],
        },
      ],
      config: {
        responseModalities: ['IMAGE'],
        imageConfig: {
          aspectRatio: '9:16',
          imageSize: '1K',
        },
      },
    }),
    signal
  );
  const parts = response.candidates?.[0]?.content?.parts ?? [];
  const imagePart = parts.find(p => p.inlineData?.data);

  if (!imagePart?.inlineData?.data) {
    throw { statusCode: 500, message: 'AI 未回傳圖片，請稍後再試' };
  }

  const rawBuffer = Buffer.from(imagePart.inlineData.data, 'base64');
  return postProcessGeneratedImage(rawBuffer);
}
