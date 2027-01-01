import katex from "katex"

const expressions = await Bun.stdin.json()
const rendered = expressions.map(([tex, displayMode]) => katex.renderToString(tex, {
  displayMode,
  throwOnError: true,
  strict: "error",
  trust: false,
  output: "htmlAndMathml",
}))
process.stdout.write(JSON.stringify(rendered))
