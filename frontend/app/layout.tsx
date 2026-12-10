import type { Metadata } from "next";
import "./globals.css";
import Footer from "./nav/Footer";

export const metadata: Metadata = {
  title: "AIS Query Assistant",
  description: "Ask questions about historical AIS vessel data and inspect the results on a map.",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en" className="dark">
      <body className="flex min-h-screen flex-col bg-neutral-950 text-neutral-100 antialiased">
        <main className="flex flex-1 flex-col">{children}</main>
        <Footer />
      </body>
    </html>
  );
}
