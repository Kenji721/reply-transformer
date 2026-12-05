import "./globals.css";
import Navbar from "@/components/Navbar";
export const metadata = {
  title: "Reply Transformer",
  description:
    "Explore a Spanish conversational transformer trained from scratch.",
};
export default function Layout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>
        <Navbar>{children}</Navbar>
      </body>
    </html>
  );
}
