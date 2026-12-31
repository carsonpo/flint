// Cloudflare Workers Static Assets entry for Flint docs (https://flintlang.sh).
// Redirects www.flintlang.sh -> flintlang.sh (301) and serves pre-built static assets
// directly from Cloudflare's edge with zero container cold-start.

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    if (url.hostname === "www.flintlang.sh") {
      url.hostname = "flintlang.sh";
      return Response.redirect(url.toString(), 301);
    }
    const resp = await env.ASSETS.fetch(request);
    if (url.pathname === "/sw.js") {
      const headers = new Headers(resp.headers);
      headers.set("cache-control", "no-store");
      return new Response(resp.body, {
        status: resp.status,
        statusText: resp.statusText,
        headers,
      });
    }
    return resp;
  },
};
