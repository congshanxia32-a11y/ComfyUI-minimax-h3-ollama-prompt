import { app } from "/scripts/app.js";

const NODE_NAME = "MiniMaxH3PromptEnhancerOllama";

const LABELS = {
  ollama_url: "Ollama URL",
  model: "生成モデル",
  timeout_seconds: "タイムアウト（秒）",
  system_prompt: "システムプロンプト",
  japanese_idea: "日本語の動画アイデア",
  character_context: "キャラクター設定",
  location_context: "場所・背景設定",
  additional_instruction: "追加指示",
  content_mode: "コンテンツモード",
  shot_structure: "ショット構成",
  continuity_priority: "連続性の優先度",
  camera_motion: "カメラワーク",
  camera_detail: "カメラ詳細",
  subject_motion: "被写体の動き",
  motion_intensity: "動きの強さ",
  bgm_enabled: "BGMを含める",
  bgm_description: "BGMの内容",
  sfx_enabled: "効果音を含める",
  sfx_description: "効果音の内容",
  dialogue_enabled: "台詞を含める",
  dialogue_text: "台詞本文",
  voice_description: "声の説明",
  audio_mix_instruction: "音声ミックス指示",
  image_analysis_enabled: "参照画像を解析",
  vision_model: "Visionモデル",
  image_analysis_instruction: "画像解析の追加指示",
};

const SOCKET_LABELS = {
  image: "参照画像",
  english_prompt: "英語プロンプト出力",
};

app.registerExtension({
  name: "MiniMaxH3PromptEnhancer.JapaneseUI",

  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData?.name !== NODE_NAME) {
      return;
    }

    const originalNodeCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      if (originalNodeCreated) {
        originalNodeCreated.apply(this, arguments);
      }

      for (const widget of this.widgets || []) {
        const label = LABELS[widget.name];
        if (!label) {
          continue;
        }
        widget.label = label;
      }

      for (const socket of this.inputs || []) {
        if (SOCKET_LABELS[socket.name]) {
          socket.label = SOCKET_LABELS[socket.name];
        }
      }
      for (const socket of this.outputs || []) {
        if (SOCKET_LABELS[socket.name]) {
          socket.label = SOCKET_LABELS[socket.name];
        }
      }

      this.title = "MiniMax H3プロンプト強化（Ollama）";
      this.setDirtyCanvas(true, true);
    };
  },
});
