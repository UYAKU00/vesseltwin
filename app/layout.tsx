import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "VesselTwin AI",
  description: "面向科研的患者特异性血管数字孪生建模平台。",
  icons: { icon: "/favicon.svg", shortcut: "/favicon.svg" },
  other: { "codex-preview": "development" },
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return <html lang="zh-CN"><body>{children}</body></html>;
}
