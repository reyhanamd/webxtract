# Webxtract Tiny

Experimental Node.js article extraction from raw HTML. Requires Node 20 or newer and a local build with private weights.

```js
import { extract } from './tiny.mjs'

const { title, authors, publishedAt, bodyText } = await extract(html, { url })
```

The URL supplies context. The extractor does not fetch pages or run page scripts. Readability is used only in offline experiments. See EXPERIMENTS.md in the source repository for training and evaluation.
