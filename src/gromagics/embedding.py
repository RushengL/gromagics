import requests
from chromadb import Documents, Embeddings, EmbeddingFunction
from typing import cast
from urllib.parse import urljoin


class OllamaEmbedder(EmbeddingFunction):
    def __init__(self, url: str = "http://localhost:11434/api/",
                 model: str = "bge-m3"):
        self.url = urljoin(url, "embeddings")
        self.model = model
        self.headers = {
            "Content-Type": "application/json"
        }

    def __call__(self, input: Documents) -> Embeddings:
        """将文本列表发送到 Ollama embeddings API 进行处理"""
        embeddings = []

        for text in input:
            payload = {
                "model": self.model,
                "prompt": text
            }

            response = requests.post(
                self.url,
                headers=self.headers,
                json=payload,
                timeout=300  # 设置超时时间（根据实际情况调整）
            )

            # 处理 API 响应
            if response.status_code != 200:
                raise Exception(f"Ollama API调用失败: {response.text}")

            # 解析 Ollama 响应
            result = response.json()

            # Ollama embeddings API 返回格式：
            # {
            #   "embedding": [0.1, 0.2, 0.3, ...]
            # }
            embedding = result.get("embedding")
            if embedding is None:
                raise Exception("未找到嵌入向量")

            embeddings.append(embedding)

        return cast(Embeddings, embeddings)

