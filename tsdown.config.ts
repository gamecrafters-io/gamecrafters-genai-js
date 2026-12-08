import {defineConfig} from 'tsdown';

// Bundles the package into ES modules with their type declarations. Zod and
// the optional provider SDKs stay external, so each provider uses the SDK that
// the consumer installed. tsdown reads the options from the default export.
export default defineConfig({
  outDir: 'build',
  tsconfig: 'tsconfig.build.json',
  dts: true,
  fixedExtension: false,
});
