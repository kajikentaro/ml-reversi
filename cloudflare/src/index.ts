// Port of kajikentaro/ml-reversi (FastAPI + TFLite) to Cloudflare Workers.
import { infer } from "./model";

type Grid = number[][];

class HttpError extends Error {
  constructor(public status: number, public detail: string) {
    super(detail);
  }
}

// utils.Board.reverse と同じ: 置けるなら post_player を更新して true
function reverse(postPlayer: Grid, postAudience: Grid, row: number, col: number): boolean {
  if (postPlayer[row][col] + postAudience[row][col] >= 1) return false;
  let done = false;
  const dirs = [[0, 1], [1, 0], [-1, 0], [0, -1], [1, 1], [1, -1], [-1, 1], [-1, -1]];
  for (const [dr, dc] of dirs) {
    const may: [number, number][] = [];
    let doReverse = false;
    let r = row, c = col;
    while (true) {
      r += dr; c += dc;
      if (r >= 8 || c >= 8 || r < 0 || c < 0) break;
      if (postPlayer[r][c] === 1) { doReverse = true; break; }
      if (postAudience[r][c] === 1) { may.push([r, c]); continue; }
      break;
    }
    if (doReverse && may.length >= 1) {
      postPlayer[row][col] = 1;
      done = true;
      for (const [pr, pc] of may) { postPlayer[pr][pc] = 1; postAudience[pr][pc] = 0; }
    }
  }
  return done;
}

export function predict(field: Grid, color: number): { res: [number, number] | null; tries: number } {
  const player: Grid = [], audience: Grid = [];
  const input = new Float32Array(128);
  for (let i = 0; i < 8; i++) {
    player.push(Array(8).fill(0)); audience.push(Array(8).fill(0));
    for (let j = 0; j < 8; j++) {
      if (field[i][j] === 0) continue;
      if (field[i][j] === color) { player[i][j] = 1; input[i * 8 + j] = 1; }
      else { audience[i][j] = 1; input[64 + i * 8 + j] = 1; }
    }
  }
  const y = infer(input);
  let res: [number, number] | null = null;
  let i = 0;
  for (i = 0; i < 64; i++) {
    // np.argmax と同じく最初の最大値
    let best = -Infinity, br = 0, bc = 0;
    for (let r = 0; r < 8; r++) for (let c = 0; c < 8; c++) if (y[r][c] > best) { best = y[r][c]; br = r; bc = c; }
    if (reverse(player, audience, br, bc)) { res = [br, bc]; break; }
    y[br][bc] = 0;
  }
  return { res, tries: Math.min(i, 63) };
}

function validate(body: unknown): { field: Grid; color: number } {
  const b = body as { field?: unknown; color?: unknown };
  if (!b || !Array.isArray(b.field) || !b.field.every((l) => Array.isArray(l) && l.every(Number.isInteger)) || !Number.isInteger(b.color)) {
    throw new HttpError(422, "Unprocessable Entity");
  }
  const field = b.field as Grid, color = b.color as number;
  if (color !== 1 && color !== 2) throw new HttpError(421, "'color' must be [1-2] number.");
  if (field.length !== 8) throw new HttpError(421, "'field' must have 8*8 length.");
  for (const line of field) {
    if (line.length !== 8) throw new HttpError(421, "'field' must have 8*8 length.");
    for (const v of line) if (v < 0 || v >= 3) throw new HttpError(421, "Each element in 'field' must be [0-2] number.");
  }
  return { field, color };
}

const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });

export default {
  async fetch(req: Request): Promise<Response> {
    const { pathname } = new URL(req.url);
    if (req.method !== "POST" || (pathname !== "/" && pathname !== "/text")) {
      return json({ detail: req.method !== "POST" && (pathname === "/" || pathname === "/text") ? "Method Not Allowed" : "Not Found" },
        pathname === "/" || pathname === "/text" ? 405 : 404);
    }
    try {
      const { field, color } = validate(await req.json().catch(() => null));
      const { res, tries } = predict(field, color);
      if (pathname === "/") {
        // Python の json.dumps([r, c]) と同じ書式 "[r, c]"
        return res ? json({ status: "success", n: tries, response: `[${res[0]}, ${res[1]}]` }) : json({ status: "NG" });
      }
      if (!res) return new Response("Internal Server Error", { status: 500 }); // 元実装も None で例外
      return json(`${res[0]} ${res[1]}`);
    } catch (e) {
      if (e instanceof HttpError) return json({ detail: e.detail }, e.status);
      throw e;
    }
  },
} satisfies ExportedHandler;
