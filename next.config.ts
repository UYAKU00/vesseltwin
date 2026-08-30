import type { NextConfig } from "next";

const apiTarget = process.env.VESSELTWIN_API_INTERNAL_URL || "http://127.0.0.1:8000";

const nextConfig: NextConfig = {
  async rewrites() {
    return [
      { source: "/api/:path*", destination: `${apiTarget}/api/:path*` },
      { source: "/health", destination: `${apiTarget}/health` },
      { source: "/docs", destination: `${apiTarget}/docs` },
      { source: "/openapi.json", destination: `${apiTarget}/openapi.json` },
    ];
  },
};

export default nextConfig;
