import type { Metadata } from "next";
import "./globals.css";
import Footer from "./nav/Footer";
import Header from "./nav/Header";

export const metadata: Metadata = {
  title: "Assistant",
  description: "A simple chat interface.",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en" className="dark">
      <body className="flex min-h-screen flex-col bg-neutral-950 text-neutral-100 antialiased">
        <Header />
        <main className="flex flex-1 flex-col">{children}</main>
        <Footer />
      </body>
    </html>
  );
}