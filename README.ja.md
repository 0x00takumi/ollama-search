# ollama-search

Ollama のモデルに SearXNG の Web 検索を使わせるチャット。Python は標準ライブラリのみ。

## 起動

```bash
export SEARXNG_SECRET=$(openssl rand -hex 32)
docker compose up -d
curl -s 'http://127.0.0.1:8888/search?q=test&format=json' | head -c 300
python3 chat.py
```

| オプション | 内容 |
|---|---|
| `--model NAME` | 使うモデル（既定: `qwen3:8b`） |
| `--think` | 思考を有効にする。精度は上がる場合があるが CPU では遅い |
| `--show-thinking` | 思考を有効にして標準エラーに表示する |
| `--docs DIR` | Web 検索の代わりに `DIR` 内の `.md` / `.txt` を使う |

`--docs` では質問に近い断片だけをモデルに渡し、検索語句を外部に送らない。

接続先は環境変数 `OLLAMA_URL` と `SEARXNG_URL` で変更できる。

## 安全上の制限

検索結果は信頼できない入力で、間接プロンプトインジェクションの経路になる。

- モデルにツールは渡さない。検索はプログラムが 1 回の質問につき最大 1 回実行する。
- 渡すのはスニペットだけで、ページ本文は取得しない。
- 検索結果は会話履歴に残さない。
- SearXNG は `127.0.0.1` のみで待ち受ける。

システムプロンプトの注意書きは緩和策であり、防御の保証にはならない。
検索語句は SearXNG 経由で外部の検索エンジンに送られる。

## テスト

```bash
python3 -m unittest test_chat.py
```
