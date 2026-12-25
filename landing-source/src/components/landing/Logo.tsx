interface LogoProps {
  className?: string;
}

/** Share the original retina mark with the browser tab and Flask pages. */
export function Logo({ className = "h-8 w-8" }: LogoProps) {
  return (
    <img
      src={`${import.meta.env.BASE_URL}favicon.png`}
      alt=""
      width={32}
      height={32}
      className={className}
    />
  );
}
