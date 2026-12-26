import type { Metadata } from "next";
import { Plus_Jakarta_Sans } from "next/font/google";
import "./globals.css";
import { AppShell } from "@/components/AppShell";
import { MediClaimProvider } from "@/components/MediClaimProvider";

const plusJakarta = Plus_Jakarta_Sans({
  subsets: ["latin"],
  weight: ["400", "500", "600", "700", "800"],
  variable: "--font-plus-jakarta",
  display: "swap",
});

export const metadata: Metadata = {
  title: "MediClaim — Prior-Authorization Control",
  description:
    "ML-powered health-insurance prior-authorization platform with calibrated risk scoring, SHAP explanations, citation verification, and tamper-evident audit ledger.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className={plusJakarta.variable}>
      <body className="font-sans antialiased bg-canvas text-charcoal min-h-screen">
        <MediClaimProvider>
          <AppShell>{children}</AppShell>
        </MediClaimProvider>
      </body>
    </html>
  );
}
