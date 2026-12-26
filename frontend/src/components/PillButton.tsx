"use client";

import React from "react";
import Link from "next/link";
import { ChevronsRight } from "lucide-react";

type Variant = "white" | "lime" | "charcoal" | "amber" | "red";

const VARIANT_CLASSES: Record<
  Variant,
  { container: string; circle: string; icon: string }
> = {
  white: {
    container: "bg-white text-charcoal hover:bg-soft border border-border-subtle/70",
    circle: "bg-charcoal",
    icon: "text-white",
  },
  lime: {
    container: "bg-lime-primary text-charcoal hover:brightness-95",
    circle: "bg-charcoal",
    icon: "text-white",
  },
  charcoal: {
    container: "bg-charcoal text-white hover:bg-[#313633]",
    circle: "bg-lime-primary",
    icon: "text-charcoal",
  },
  amber: {
    container: "bg-amber-bg text-amber-text hover:bg-[#fde68a] border border-amber-accent/30",
    circle: "bg-amber-accent",
    icon: "text-white",
  },
  red: {
    container: "bg-red-bg text-red-text hover:bg-[#fecaca] border border-red-accent/30",
    circle: "bg-red-accent",
    icon: "text-white",
  },
};

interface PillButtonProps
  extends React.ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: Variant;
  size?: "sm" | "md" | "lg";
  fullWidth?: boolean;
  href?: string;
}

export function PillButton({
  children,
  variant = "white",
  size = "md",
  fullWidth = false,
  className = "",
  href,
  type = "button",
  disabled,
  ...rest
}: PillButtonProps) {
  const styles = VARIANT_CLASSES[variant];
  const sizeClass =
    size === "sm"
      ? "h-10 pl-4 pr-1.5 text-xs gap-2.5"
      : size === "lg"
      ? "h-13 pl-6 pr-2 text-sm gap-4"
      : "h-11 pl-5 pr-1.5 text-sm gap-3";
  const circleSize =
    size === "sm" ? "w-7 h-7" : size === "lg" ? "w-9 h-9" : "w-8 h-8";

  const classes = `inline-flex items-center justify-between rounded-full font-semibold tracking-tight transition-all cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed ${styles.container} ${sizeClass} ${
    fullWidth ? "w-full" : ""
  } ${className}`;

  const inner = (
    <>
      <span className="flex-1 text-center truncate">{children}</span>
      <span
        className={`shrink-0 ${circleSize} rounded-full flex items-center justify-center ${styles.circle}`}
      >
        <ChevronsRight className={`w-4 h-4 ${styles.icon}`} />
      </span>
    </>
  );

  if (href) {
    return (
      <Link href={href} className={classes}>
        {inner}
      </Link>
    );
  }

  return (
    <button type={type} disabled={disabled} className={classes} {...rest}>
      {inner}
    </button>
  );
}
