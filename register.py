# Copyright (c) 2025, Alibaba Cloud and its affiliates;
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Registration function for explicit use
def register_funaudiochat():
    """Register FunAudioChat classes with AutoConfig and AutoModel."""
    import sys
    from pathlib import Path
    import importlib
    
    # Ensure repo root is on sys.path for imports
    REPO_ROOT = Path(__file__).resolve().parent
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    else:
        # Move repo root to front to avoid shadowing by other paths.
        sys.path.remove(str(REPO_ROOT))
        sys.path.insert(0, str(REPO_ROOT))

    # If another 'configs' module was imported earlier (from elsewhere),
    # remove it so we can import the local package.
    existing_configs = sys.modules.get("configs")
    if existing_configs is not None:
        existing_file = getattr(existing_configs, "__file__", "")
        if existing_file and str(REPO_ROOT) not in existing_file:
            for key in list(sys.modules.keys()):
                if key == "configs" or key.startswith("configs."):
                    del sys.modules[key]
            importlib.invalidate_caches()

    # Diagnostic: show which configs package is resolved after path fixes.
    try:
        import configs as _configs
        _cfg_file = getattr(_configs, "__file__", None)
        print(f"[register_funaudiochat] configs resolved to: {_cfg_file}")
    except Exception as e:
        print(f"[register_funaudiochat] failed to import configs: {e}")
    
    from transformers import AutoConfig, AutoModelForSeq2SeqLM, AutoProcessor
    from configs.funaudiochat_config import FunAudioChatConfig
    from configs.funaudiochat_audioencoder_config import FunAudioChatAudioEncoderConfig
    from models.pipeline import FunAudioChatForConditionalGeneration
    from processing.funaudiochat_processor import FunAudioChatProcessor
    
    # Register configurations
    AutoConfig.register("funaudiochat", FunAudioChatConfig)
    AutoConfig.register("funaudiochat_audio_encoder", FunAudioChatAudioEncoderConfig)
    
    # Register processor
    AutoProcessor.register(FunAudioChatConfig, FunAudioChatProcessor)
    
    # Register model
    AutoModelForSeq2SeqLM.register(FunAudioChatConfig, FunAudioChatForConditionalGeneration)
