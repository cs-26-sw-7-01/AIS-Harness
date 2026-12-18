import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  // `next build` also writes a minimal server to .next/standalone, which the Docker image runs.
  output: "standalone",
};

export default nextConfig;
